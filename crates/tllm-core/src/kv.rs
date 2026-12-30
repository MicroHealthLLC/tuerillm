//! Paged KV cache bookkeeping with automatic prefix caching.
//!
//! The GPU holds a pool of fixed-size blocks (`block_size` tokens each, across all
//! attention layers). Each sequence owns a block table. Full blocks are content-hashed
//! (hash of the previous block's hash + its tokens), so identical prompt prefixes —
//! system prompts, tool schemas, few-shot examples, earlier chat turns — map to the
//! same physical blocks and skip prefill entirely. Freed hashed blocks stay cached
//! (LRU) until the pool needs them.
//!
//! Design follows vLLM's / mistral.rs's paged attention block manager.

use std::collections::{HashMap, VecDeque};

pub type BlockId = u32;
pub type SeqId = u64;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum KvError {
    #[error("out of KV blocks")]
    OutOfBlocks,
    #[error("unknown sequence {0}")]
    UnknownSeq(SeqId),
}

#[derive(Debug, Default)]
struct Block {
    refs: u32,
    hash: Option<u64>,
}

#[derive(Debug)]
struct SeqState {
    blocks: Vec<BlockId>,
    tokens: Vec<u32>,
    /// Hash of the last full block (chain head).
    last_hash: u64,
    /// Hash-chain seed: identical tokens under a different seed (loop count) never share blocks.
    seed: u64,
    hashed_blocks: usize,
    /// Maximum token index eligible for content-addressed prefix caching (`None` = all full blocks).
    prefix_cache_limit: Option<usize>,
}

#[derive(Debug)]
pub struct BlockManager {
    block_size: usize,
    blocks: Vec<Block>,
    free: VecDeque<BlockId>,
    /// Blocks with refs == 0 but still holding a cached prefix, in LRU order.
    cached_lru: VecDeque<BlockId>,
    by_hash: HashMap<u64, BlockId>,
    seqs: HashMap<SeqId, SeqState>,
    prefix_cache: bool,
    pub stats: KvStats,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct KvStats {
    pub prefix_hit_tokens: u64,
    pub prefix_query_tokens: u64,
    pub evictions: u64,
}

const SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Prefix-cache partition key for a request's recurrent loop count: KV computed at K loops is
/// never reused at another K. `None`/`0` (no looped model) keeps the historical key 0.
pub fn prefix_key(loops: Option<u32>) -> u64 {
    loops.filter(|&k| k > 0).map_or(0, |k| (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn hash_block(prev: u64, tokens: &[u32]) -> u64 {
    // FNV-1a over (prev, tokens): fast, deterministic across restarts.
    let mut h = SEED ^ prev.rotate_left(17);
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

impl BlockManager {
    pub fn new(num_blocks: usize, block_size: usize, prefix_cache: bool) -> Self {
        Self {
            block_size,
            blocks: (0..num_blocks).map(|_| Block::default()).collect(),
            free: (0..num_blocks as BlockId).collect(),
            cached_lru: VecDeque::new(),
            by_hash: HashMap::new(),
            seqs: HashMap::new(),
            prefix_cache,
            stats: KvStats::default(),
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }
    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }
    /// Blocks that could be handed out now (free + evictable cached).
    pub fn available(&self) -> usize {
        self.free.len() + self.cached_lru.len()
    }
    pub fn blocks_for(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.block_size)
    }
    pub fn block_table(&self, seq: SeqId) -> Option<&[BlockId]> {
        self.seqs.get(&seq).map(|s| s.blocks.as_slice())
    }
    pub fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs.get(&seq).map_or(0, |s| s.tokens.len())
    }

    /// Count how many leading tokens of `tokens` match existing hashed blocks in the prefix cache
    /// without mutating LRU order or reference counts (used by SGLang-style `lpm` scheduling).
    pub fn cached_prefix_len(&self, tokens: &[u32], limit: Option<usize>) -> usize {
        self.cached_prefix_len_keyed(tokens, limit, 0)
    }

    /// [`Self::cached_prefix_len`] within the cache partition `key` (see [`prefix_key`]).
    pub fn cached_prefix_len_keyed(&self, tokens: &[u32], limit: Option<usize>, key: u64) -> usize {
        if !self.prefix_cache {
            return 0;
        }
        let max_toks = limit.map_or(tokens.len(), |l| l.min(tokens.len()));
        let full_blocks = max_toks / self.block_size;
        let mut h = key;
        let mut matched = 0usize;
        for bi in 0..full_blocks {
            let chunk = &tokens[bi * self.block_size..(bi + 1) * self.block_size];
            h = hash_block(h, chunk);
            if self.by_hash.contains_key(&h) {
                matched += self.block_size;
            } else {
                break;
            }
        }
        matched
    }

    fn take_block(&mut self) -> Result<BlockId, KvError> {
        if let Some(b) = self.free.pop_front() {
            return Ok(b);
        }
        let b = self.cached_lru.pop_front().ok_or(KvError::OutOfBlocks)?;
        if let Some(h) = self.blocks[b as usize].hash.take() {
            self.by_hash.remove(&h);
        }
        self.stats.evictions += 1;
        Ok(b)
    }

    fn incref(&mut self, b: BlockId) {
        let blk = &mut self.blocks[b as usize];
        if blk.refs == 0 {
            if let Some(pos) = self.cached_lru.iter().position(|&x| x == b) {
                self.cached_lru.remove(pos);
            }
        }
        blk.refs += 1;
    }

    fn decref(&mut self, b: BlockId) {
        let blk = &mut self.blocks[b as usize];
        blk.refs -= 1;
        if blk.refs == 0 {
            if blk.hash.is_some() && self.prefix_cache {
                self.cached_lru.push_back(b);
            } else {
                blk.hash = None;
                self.free.push_back(b);
            }
        }
    }

    /// Admit a new sequence with its prompt. Reuses cached prefix blocks and returns how
    /// many prompt tokens are already in cache (prefill can start there). At least one
    /// token is always left to compute so the model produces logits.
    /// `prefix_cache_limit` caps the max token index eligible for content-addressed prefix
    /// caching (`None` = all full blocks, `Some(pos)` = only blocks strictly before `pos`,
    /// i.e. `b * block_size + block_size <= pos`).
    pub fn allocate(
        &mut self,
        seq: SeqId,
        prompt: &[u32],
        prefix_cache_limit: Option<usize>,
    ) -> Result<usize, KvError> {
        self.allocate_keyed(seq, prompt, prefix_cache_limit, 0)
    }

    /// [`Self::allocate`] within the cache partition `key` (see [`prefix_key`]): only blocks
    /// sealed under the same key are reused.
    pub fn allocate_keyed(
        &mut self,
        seq: SeqId,
        prompt: &[u32],
        prefix_cache_limit: Option<usize>,
        key: u64,
    ) -> Result<usize, KvError> {
        let bs = self.block_size;
        let mut blocks = vec![];
        let mut prev = key;
        let mut cached_tokens = 0;
        let mut hashed = 0;
        if self.prefix_cache {
            // Never treat the very last token as cached, and never cache at or past `prefix_cache_limit`.
            let max_cached = prompt.len().saturating_sub(1);
            let eligible = prefix_cache_limit.map_or(max_cached, |lim| lim.min(max_cached));
            let full = eligible / bs;
            for i in 0..full {
                let h = hash_block(prev, &prompt[i * bs..(i + 1) * bs]);
                match self.by_hash.get(&h).copied() {
                    Some(b) => {
                        self.incref(b);
                        blocks.push(b);
                        prev = h;
                        cached_tokens += bs;
                        hashed += 1;
                    }
                    None => break,
                }
            }
            self.stats.prefix_query_tokens += prompt.len() as u64;
            self.stats.prefix_hit_tokens += cached_tokens as u64;
        }
        let need = self.blocks_for(prompt.len()).saturating_sub(blocks.len());
        if need > self.available() {
            for b in blocks {
                self.decref(b);
            }
            return Err(KvError::OutOfBlocks);
        }
        for _ in 0..need {
            let b = self.take_block()?;
            self.blocks[b as usize].refs = 1;
            blocks.push(b);
        }
        let mut st = SeqState {
            blocks,
            tokens: prompt.to_vec(),
            last_hash: prev,
            seed: key,
            hashed_blocks: hashed,
            prefix_cache_limit,
        };
        self.seal_full_blocks(&mut st);
        self.seqs.insert(seq, st);
        Ok(cached_tokens)
    }

    /// Register hashes for newly completed blocks so later requests can share them.
    fn seal_full_blocks(&mut self, st: &mut SeqState) {
        if !self.prefix_cache {
            return;
        }
        let bs = self.block_size;
        let cap = st.prefix_cache_limit.map_or(st.tokens.len(), |lim| lim.min(st.tokens.len()));
        while (st.hashed_blocks + 1) * bs <= cap {
            let i = st.hashed_blocks;
            let h = hash_block(st.last_hash, &st.tokens[i * bs..(i + 1) * bs]);
            let b = st.blocks[i];
            if self.blocks[b as usize].hash.is_none() && !self.by_hash.contains_key(&h) {
                self.blocks[b as usize].hash = Some(h);
                self.by_hash.insert(h, b);
            }
            st.last_hash = h;
            st.hashed_blocks += 1;
        }
    }

    /// Can `n` more tokens be appended to `seq` without running out?
    pub fn can_append(&self, seq: SeqId, n: usize) -> bool {
        let Some(s) = self.seqs.get(&seq) else { return false };
        let need = self.blocks_for(s.tokens.len() + n).saturating_sub(s.blocks.len());
        need <= self.available()
    }

    /// Append generated tokens (accepted speculative tokens included).
    pub fn append(&mut self, seq: SeqId, tokens: &[u32]) -> Result<(), KvError> {
        let mut st = self.seqs.remove(&seq).ok_or(KvError::UnknownSeq(seq))?;
        let need = self.blocks_for(st.tokens.len() + tokens.len()).saturating_sub(st.blocks.len());
        if need > self.available() {
            self.seqs.insert(seq, st);
            return Err(KvError::OutOfBlocks);
        }
        for _ in 0..need {
            let b = self.take_block()?;
            self.blocks[b as usize].refs = 1;
            st.blocks.push(b);
        }
        st.tokens.extend_from_slice(tokens);
        self.seal_full_blocks(&mut st);
        self.seqs.insert(seq, st);
        Ok(())
    }

    /// Overwrite the token at `pos` (async scheduling commits a placeholder for the token the GPU
    /// is still producing and patches it here once sampled). Content hashes of blocks at or after
    /// `pos` are dropped and re-sealed so the prefix cache never indexes a placeholder.
    pub fn set_token(&mut self, seq: SeqId, pos: usize, tok: u32) -> Result<(), KvError> {
        let mut st = self.seqs.remove(&seq).ok_or(KvError::UnknownSeq(seq))?;
        if pos >= st.tokens.len() || st.tokens[pos] == tok {
            self.seqs.insert(seq, st);
            return Ok(());
        }
        st.tokens[pos] = tok;
        let bs = self.block_size;
        let first = pos / bs;
        if st.hashed_blocks > first {
            for &b in &st.blocks[first..st.hashed_blocks] {
                if let Some(h) = self.blocks[b as usize].hash {
                    if self.by_hash.get(&h) == Some(&b) && self.blocks[b as usize].refs <= 1 {
                        self.by_hash.remove(&h);
                        self.blocks[b as usize].hash = None;
                    }
                }
            }
            st.hashed_blocks = 0;
            st.last_hash = st.seed;
            while st.hashed_blocks < first {
                let i = st.hashed_blocks;
                st.last_hash = hash_block(st.last_hash, &st.tokens[i * bs..(i + 1) * bs]);
                st.hashed_blocks += 1;
            }
            self.seal_full_blocks(&mut st);
        }
        self.seqs.insert(seq, st);
        Ok(())
    }

    /// Drop rejected speculative tokens from the tail.
    pub fn truncate(&mut self, seq: SeqId, len: usize) -> Result<(), KvError> {
        let mut st = self.seqs.remove(&seq).ok_or(KvError::UnknownSeq(seq))?;
        st.tokens.truncate(len);
        let keep = self.blocks_for(len);
        while st.blocks.len() > keep {
            let b = st.blocks.pop().unwrap();
            self.decref(b);
        }
        let cap = st.prefix_cache_limit.map_or(len, |lim| lim.min(len));
        if st.hashed_blocks > cap / self.block_size {
            // Re-derive the chain head for the shortened prefix.
            st.hashed_blocks = 0;
            st.last_hash = st.seed;
            let mut s2 = st;
            let bs = self.block_size;
            while (s2.hashed_blocks + 1) * bs <= cap {
                let i = s2.hashed_blocks;
                s2.last_hash = hash_block(s2.last_hash, &s2.tokens[i * bs..(i + 1) * bs]);
                s2.hashed_blocks += 1;
            }
            st = s2;
        }
        self.seqs.insert(seq, st);
        Ok(())
    }

    /// Fork `src` into `dst` sharing all blocks (n>1 sampling / beam). Copy-on-write of
    /// the partially filled last block is the backend's job; we give `dst` its own.
    pub fn fork(&mut self, src: SeqId, dst: SeqId) -> Result<(), KvError> {
        let (blocks, tokens, last_hash, seed, hashed, prefix_cache_limit) = {
            let s = self.seqs.get(&src).ok_or(KvError::UnknownSeq(src))?;
            (s.blocks.clone(), s.tokens.clone(), s.last_hash, s.seed, s.hashed_blocks, s.prefix_cache_limit)
        };
        let partial = tokens.len() % self.block_size != 0;
        let mut new_blocks = Vec::with_capacity(blocks.len());
        for (i, &b) in blocks.iter().enumerate() {
            if partial && i == blocks.len() - 1 {
                let nb = self.take_block()?;
                self.blocks[nb as usize].refs = 1;
                new_blocks.push(nb);
            } else {
                self.incref(b);
                new_blocks.push(b);
            }
        }
        self.seqs.insert(
            dst,
            SeqState { blocks: new_blocks, tokens, last_hash, seed, hashed_blocks: hashed, prefix_cache_limit },
        );
        Ok(())
    }

    pub fn free(&mut self, seq: SeqId) {
        if let Some(st) = self.seqs.remove(&seq) {
            for b in st.blocks.into_iter().rev() {
                self.decref(b);
            }
        }
    }

    pub fn usage(&self) -> f64 {
        1.0 - self.free.len() as f64 / self.blocks.len().max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_sharing() {
        let mut m = BlockManager::new(16, 4, true);
        let sys: Vec<u32> = (0..12).collect();
        let mut a = sys.clone();
        a.extend([100, 101]);
        assert_eq!(m.allocate(1, &a, None).unwrap(), 0);
        let mut b = sys.clone();
        b.extend([200, 201, 202]);
        // 3 full shared blocks = 12 cached tokens.
        assert_eq!(m.allocate(2, &b, None).unwrap(), 12);
        assert_eq!(m.block_table(1).unwrap()[..3], m.block_table(2).unwrap()[..3]);
        m.free(1);
        m.free(2);
        // Cached blocks survive free and are reused by a third request.
        let mut c = sys.clone();
        c.push(7);
        assert_eq!(m.allocate(3, &c, None).unwrap(), 12);
        assert!(m.stats.prefix_hit_tokens >= 24);
    }

    #[test]
    fn prefix_cache_is_partitioned_by_loop_count() {
        let mut m = BlockManager::new(32, 4, true);
        let p: Vec<u32> = (0..13).collect();
        let (k1, k4) = (prefix_key(Some(1)), prefix_key(Some(4)));
        assert_ne!(k1, k4);
        assert_eq!(m.allocate_keyed(1, &p, None, k4).unwrap(), 0);
        m.free(1);
        // Same tokens at K=1 must miss; at K=4 must hit (3 full blocks).
        assert_eq!(m.cached_prefix_len_keyed(&p, None, k1), 0);
        assert_eq!(m.allocate_keyed(2, &p, None, k1).unwrap(), 0);
        m.free(2);
        assert_eq!(m.cached_prefix_len_keyed(&p, None, k4), 12);
        assert_eq!(m.allocate_keyed(3, &p, None, k4).unwrap(), 12);
        assert_eq!(m.allocate_keyed(4, &p, None, k1).unwrap(), 12);
    }

    #[test]
    fn multimodal_prefix_cache_limit_prevents_collision() {
        let mut m = BlockManager::new(32, 4, true);
        // System prompt (0..8 = 2 full blocks), then [IMG] placeholders at 8..16, then question at 16..20.
        let prompt: Vec<u32> = (0..20).collect();
        // Image A at offset 9 (inside block 2, which covers 8..12 -> only blocks 0 and 1 strictly before 9 are eligible!).
        assert_eq!(m.allocate(1, &prompt, Some(9)).unwrap(), 0);
        // Image B with IDENTICAL token IDs and offset 9: must reuse ONLY blocks 0..2 (8 tokens), NEVER block 2..4!
        assert_eq!(m.allocate(2, &prompt, Some(9)).unwrap(), 8);
        assert_eq!(m.block_table(1).unwrap()[..2], m.block_table(2).unwrap()[..2]);
        assert_ne!(m.block_table(1).unwrap()[2], m.block_table(2).unwrap()[2]);
        assert_ne!(m.block_table(1).unwrap()[3], m.block_table(2).unwrap()[3]);
        m.free(1);
        m.free(2);
        // Even if a text-only sequence arrives with identical IDs, blocks >= 2 from image requests were never hashed!
        assert_eq!(m.allocate(3, &prompt, None).unwrap(), 8);
    }

    #[test]
    fn last_token_never_cached() {
        let mut m = BlockManager::new(8, 4, true);
        let p: Vec<u32> = (0..8).collect();
        m.allocate(1, &p, None).unwrap();
        assert_eq!(m.allocate(2, &p, None).unwrap(), 4, "must leave the last block to compute");
    }

    #[test]
    fn oom_and_eviction() {
        let mut m = BlockManager::new(4, 4, true);
        m.allocate(1, &(0..16).collect::<Vec<_>>(), None).unwrap();
        assert_eq!(m.allocate(2, &[1, 2, 3], None), Err(KvError::OutOfBlocks));
        assert!(!m.can_append(1, 1));
        m.free(1);
        assert_eq!(m.available(), 4);
        m.allocate(2, &(100..116).collect::<Vec<_>>(), None).unwrap();
        assert!(m.stats.evictions > 0);
    }

    #[test]
    fn append_truncate_fork() {
        let mut m = BlockManager::new(32, 4, true);
        m.allocate(1, &[1, 2, 3], None).unwrap();
        m.append(1, &[4, 5, 6, 7, 8]).unwrap();
        assert_eq!(m.seq_len(1), 8);
        assert_eq!(m.block_table(1).unwrap().len(), 2);
        m.truncate(1, 5).unwrap();
        assert_eq!(m.block_table(1).unwrap().len(), 2);
        m.truncate(1, 4).unwrap();
        assert_eq!(m.block_table(1).unwrap().len(), 1);
        m.append(1, &[9]).unwrap();
        m.fork(1, 2).unwrap();
        let (a, b) = (m.block_table(1).unwrap().to_vec(), m.block_table(2).unwrap().to_vec());
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1], "partial last block is private");
        m.free(1);
        m.free(2);
        assert_eq!(m.available(), 32);
    }
}
