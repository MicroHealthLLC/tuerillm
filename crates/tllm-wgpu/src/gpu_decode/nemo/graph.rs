//! Command recording of the NemoChonk resident graph (see the parent module for the design).

use super::*;
use crate::cpu::{NemoGdpDesc, NemoIdxDesc, NemoMoeDesc};

/// The block output waiting to be folded into the streams by the next hyper-connection read.
struct Pending<'a> {
    upd: &'a wgpu::Buffer,
    /// Offset of the writing block's `[read | write | mix]` table in `hcw`.
    w_off: usize,
}

/// Optional second read of one hyper-connection kernel dispatch.
struct HcRead<'a> {
    r_off: usize,
    norm: &'a wgpu::Buffer,
    out: &'a wgpu::Buffer,
}

/// `TLLM_WGPU_NO_EAGER_SUBMIT=1` keeps the single submit per split-layer routing readback.
fn no_eager_submit() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("TLLM_WGPU_NO_EAGER_SUBMIT").is_ok_and(|v| v == "1"))
}

impl NemoGpuDecoder {
    fn copy(
        &self,
        r: &mut Rec,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        so: usize,
        d_off: usize,
    ) -> Result<()> {
        let g = r.elem_groups(len);
        let prm = CopyParams { len: len as u32, src_off: so as u32, dst_off: d_off as u32, wg_x: g.0 };
        r.dispatch(&self.base.copy, &self.base.l_ro_rw, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    fn add(&self, r: &mut Rec, a: &wgpu::Buffer, b: &wgpu::Buffer, len: usize) -> Result<()> {
        let g = r.elem_groups(len);
        let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
        r.dispatch(&self.base.add, &self.base.l_rw_ro, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn rms(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let pl = &accel.pipelines;
        let (gx, gy) = tiled_workgroups(rows as u32, r.max_wg);
        let prm = RmsNormParams { n_rows: rows as u32, dim: dim as u32, eps: self.desc.eps, wg_x: gx };
        r.dispatch(&pl.rms_norm, &pl.layout_ro_ro_rw, &[x, w, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    /// `out[rows, n_out] = x[rows, n_in] * W^T` (GEMM for batches, matvec otherwise) times the weight's tensor scale.
    fn mm(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        w: &InkWRef,
        x: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
    ) -> Result<()> {
        let pl = &accel.pipelines;
        let gw = accel.gpu_weight(&w.name).context("resident weight missing")?;
        let (n_in, n_out) = (w.n_in, w.n_out);
        let max_wg = r.max_wg;
        let single = gw.chunks.len() == 1;
        let gemm = (rows >= GEMM_MIN_ROWS && single && std::env::var_os("TLLM_WGPU_NO_GEMM").is_none())
            .then(|| pl.gemm_pipeline_for(gw.ty, n_in, n_out, rows))
            .flatten();
        if let Some(gemm) = gemm {
            let (gx, gy) = tiled_workgroups((n_out as u32).div_ceil(pl.gemm_bn_for(gw.ty, n_out, rows)), max_wg);
            let gz = (rows as u32).div_ceil(pl.gemm_bm_for(gw.ty, n_out, rows));
            let prm = MatvecParams {
                n_in: n_in as u32,
                n_out: n_out as u32,
                n_rows: rows as u32,
                out_tile_x: gx,
                w_off: gw.chunks[0].buf.w_off(),
            };
            r.dispatch(
                gemm,
                &pl.layout_ro_ro_rw,
                &[x, &gw.chunks[0].buf, out],
                bytemuck::bytes_of(&prm),
                (gx, gy, gz),
            )?;
        } else if single {
            let (pipe, rpw) = pl.matvec_pipeline_for(gw.ty, n_in).context("no matvec kernel")?;
            let (gx, gy) = pl.matvec_groups_for(gw.ty, n_out, n_in);
            let prm = MatvecParams {
                n_in: n_in as u32,
                n_out: n_out as u32,
                n_rows: rows as u32,
                out_tile_x: gx,
                w_off: gw.chunks[0].buf.w_off(),
            };
            r.dispatch(
                pipe,
                &pl.layout_ro_ro_rw,
                &[x, &gw.chunks[0].buf, out],
                bytemuck::bytes_of(&prm),
                (gx, gy, (rows as u32).div_ceil(rpw)),
            )?;
        } else if rows == 1 {
            self.chunked_matvec(accel, r, w, x, out)?;
        } else {
            bail!("multi-chunk weight {} with {rows} rows", w.name);
        }
        if gw.scale != 1.0 {
            let len = rows * n_out;
            let g = r.elem_groups(len);
            let prm = ScaleParams { len: len as u32, wg_x: g.0, scale: gw.scale, cap: 0.0 };
            r.dispatch(&self.base.scale_softcap, &self.base.l_rw, &[out], bytemuck::bytes_of(&prm), (g.0, g.1, 1))?;
        }
        Ok(())
    }

    /// One-row matvec over a weight split into row chunks (the LM head on small-binding adapters).
    fn chunked_matvec(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        w: &InkWRef,
        x: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> Result<()> {
        let pl = &accel.pipelines;
        let gw = accel.gpu_weight(&w.name).context("resident weight missing")?;
        let (pipe, _) = pl.matvec_pipeline_for(gw.ty, w.n_in).context("no matvec kernel")?;
        let mut row_start = 0usize;
        for c in &gw.chunks {
            let (gx, gy) = pl.matvec_groups_for(gw.ty, c.rows, w.n_in);
            let prm = MatvecParams {
                n_in: w.n_in as u32,
                n_out: c.rows as u32,
                n_rows: 1,
                out_tile_x: gx,
                w_off: c.buf.w_off(),
            };
            let out_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: out,
                offset: (row_start * 4) as u64,
                size: NonZeroU64::new((c.rows * 4) as u64),
            });
            r.dispatch_res(
                pipe,
                &pl.layout_ro_ro_rw,
                vec![x.as_entire_binding(), c.buf.binding(), out_res],
                bytemuck::bytes_of(&prm),
                (gx, gy, 1),
            )?;
            row_start += c.rows;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mul_mat_id(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        bank_name: &str,
        x: &wgpu::Buffer,
        jobs: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_groups: usize,
        indirect: Option<u64>,
    ) -> Result<()> {
        let pl = &accel.pipelines;
        let bank = accel.expert_banks.get(bank_name).context("resident expert bank missing")?;
        let pipe = pl.moe.mul_mat_id_pipeline_for(bank.ty, bank.n_in).context("no mul_mat_id pipeline")?;
        let (gx, gy) = pl.moe.mul_mat_id_groups_for(bank.ty, bank.n_out, bank.n_in, r.max_wg);
        let prm = MulMatIdParams {
            n_in: bank.n_in as u32,
            n_out: bank.n_out as u32,
            n_groups: n_groups as u32,
            out_tile_x: gx,
            exp_stride_bytes: bank.exp_stride_bytes as u32,
            w_off: bank.chunks[0].w_off(),
            _p2: 0,
            _p3: 0,
        };
        let bufs: [&dyn crate::wview::AsWeight; 4] = [x, &bank.chunks[0], jobs, out];
        match indirect {
            Some(at) => {
                r.dispatch_indirect(pipe, &pl.layout_ro3_rw, &bufs, bytemuck::bytes_of(&prm), &self.s.moe_args, at)
            }
            None => r.dispatch(pipe, &pl.layout_ro3_rw, &bufs, bytemuck::bytes_of(&prm), (gx, gy, n_groups as u32)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ln(
        &self,
        r: &mut Rec,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        b: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let prm = [dim as u32, self.desc.idx_eps.to_bits(), rows as u32, 0];
        r.dispatch(&self.np.ln, &self.np.l_ln, &[x, w, b, out], bytemuck::bytes_of(&prm), (rows as u32, 1, 1))
    }

    fn relu2c(&self, r: &mut Rec, a: &wgpu::Buffer, la: usize, b: &wgpu::Buffer, lb: usize) -> Result<()> {
        let g = r.elem_groups(la + lb);
        let prm = [la as u32, lb as u32, g.0, RELU_CLAMP.to_bits()];
        r.dispatch(&self.np.relu2c, &self.np.l_relu2c, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// Fold `pending` into the streams (when present) and run up to two reads (`reads[1]` is the MoE shortcut).
    fn hc(
        &self,
        r: &mut Rec,
        pending: Option<&Pending>,
        reads: [Option<&HcRead>; 2],
        tok0: usize,
        n_tok: usize,
    ) -> Result<()> {
        let s = &self.s;
        let flags =
            u32::from(pending.is_some()) | (u32::from(reads[0].is_some()) << 1) | (u32::from(reads[1].is_some()) << 2);
        let r1 = reads[0].map_or(0, |x| x.r_off);
        let r2 = reads[1].map_or(0, |x| x.r_off);
        let prm = [
            self.desc.hidden as u32,
            self.desc.eps.to_bits(),
            flags,
            pending.map_or(0, |p| p.w_off) as u32,
            r1 as u32,
            r2 as u32,
            n_tok as u32 + tok0 as u32,
            tok0 as u32,
        ];
        let upd = pending.map_or(&self.dummy, |p| p.upd);
        let (nw1, out1) = reads[0].map_or((&self.dummy, &self.dummy_rw), |x| (x.norm, x.out));
        let (nw2, out2) = reads[1].map_or((&self.dummy, &self.dummy_rw2), |x| (x.norm, x.out));
        r.dispatch(
            &self.np.hc,
            &self.np.l_hc,
            &[&s.streams, upd, &self.hcw, nw1, out1, nw2, out2],
            bytemuck::bytes_of(&prm),
            (n_tok as u32, 1, 1),
        )?;
        // `n_tok` workgroups start at token `tok0`: the kernel offsets by `tok0` and bounds by `n_tok + tok0`.
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gdp_layer(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        il: usize,
        g: &NemoGdpDesc,
        gs: &GpuSeq,
        m: usize,
        ck_on: bool,
    ) -> Result<()> {
        let s = &self.s;
        let lb = &self.layers[il];
        let mh = 3usize;
        let (nk, nv, dk, dv) = (g.nk, g.nv, g.dk, g.dv);
        let (kd, vd) = (nk * dk, nv * dv);
        let cd = mh * vd + (mh + 1) * kd;
        let st_conv = gs.conv[il].as_ref().context("missing DeltaProduct conv state")?;
        let st_s = gs.s[il].as_ref().context("missing DeltaProduct state")?;
        let ck_conv = if ck_on { gs.ck_conv[il].as_ref() } else { None };
        let ck_s = if ck_on { gs.ck_s[il].as_ref() } else { None };
        let conv_w = lb.conv_w.as_ref().context("conv weight")?;
        let adt = lb.adt.as_ref().context("a/dt")?;
        let norm_w = lb.gdp_norm.as_ref().context("gdp norm")?;
        let h = self.desc.hidden;
        let geom = GdpGeom { nk, nv, dk, dv, m: mh, d_conv: g.d_conv };
        self.mm(accel, r, &g.wv, &s.xn, &s.dp_v, m)?;
        self.mm(accel, r, &g.wk, &s.xn, &s.dp_k, m)?;
        self.mm(accel, r, &g.wq, &s.xn, &s.dp_q, m)?;
        self.mm(accel, r, &g.wz, &s.xn, &s.dn_z, m)?;
        self.mm(accel, r, &g.alpha, &s.xn, &s.dn_a, m)?;
        self.mm(accel, r, &g.beta, &s.xn, &s.dn_b, m)?;
        if self.use_fused_gdp && geom.fused_ok(false) {
            let unit = GdpScales { v: 1.0, k: 1.0, q: 1.0, z: 1.0, a: 1.0, b: 1.0 };
            self.dory.gdp_prep(
                r,
                &geom,
                (&s.dp_v, &s.dp_k, &s.dp_q),
                conv_w,
                st_conv,
                &s.dn_c,
                &s.gram,
                ck_conv,
                &self.dummy_rw,
                m,
                &unit,
            )?;
            self.dory.gdp_scan(
                r,
                &geom,
                [&s.dn_c, &s.gram, &s.dn_a, &s.dn_b, adt, st_s, &s.dn_o],
                ck_s,
                &self.dummy_rw,
                m,
                &unit,
            )?;
            self.dory.gdp_gnorm(r, &s.dn_o, &s.dn_z, norm_w, &s.dn_y, m, nk, vd / nk, self.desc.eps, 1.0)?;
        } else {
            let p = &self.base;
            self.dory.gather(r, &s.dp_v, &s.dp_k, &s.dp_q, &s.dn_qkv, m, (mh * vd, mh * kd, kd))?;
            let cprm = DnConvParams {
                ch: cd as u32,
                k: g.d_conv as u32,
                n_tok: m as u32,
                has_bias: 0,
                ck_on: u32::from(ck_conv.is_some()),
                _p1: 0,
                _p2: 0,
                _p3: 0,
            };
            r.dispatch(
                &p.dn_conv,
                &p.l_dn_conv,
                &[&s.dn_qkv, conv_w, &self.dummy, st_conv, &s.dn_c, ck_conv.unwrap_or(&self.dummy_rw)],
                bytemuck::bytes_of(&cprm),
                ((cd as u32).div_ceil(256), 1, 1),
            )?;
            let heads = (mh + 1) * nk;
            let lprm = DnL2Params {
                d: dk as u32,
                nk: nk as u32,
                stride: cd as u32,
                q_scale: 1.0 / (dk as f32).sqrt(),
                off: (mh * vd) as u32,
                heads: heads as u32,
                q_lo: (mh * nk) as u32,
                _p: 0,
            };
            r.dispatch(&p.dn_l2, &p.l_rw, &[&s.dn_c], bytemuck::bytes_of(&lprm), ((m * heads) as u32, 1, 1))?;
            let sprm = DnStepParams {
                dk: dk as u32,
                dv: dv as u32,
                nk: nk as u32,
                nv: nv as u32,
                n_tok: m as u32,
                qkv_stride: cd as u32,
                ck_on: u32::from(ck_s.is_some()),
                m: mh as u32,
                q_off: (mh * vd + mh * kd) as u32,
                k_off: (mh * vd) as u32,
                v_off: 0,
                beta_stride: (mh * nv) as u32,
            };
            r.dispatch(
                &p.dn_step,
                &p.l_dn_step,
                &[&s.dn_c, &s.dn_a, &s.dn_b, adt, st_s, &s.dn_o, ck_s.unwrap_or(&self.dummy_rw)],
                bytemuck::bytes_of(&sprm),
                ((nv * (dv / 32)) as u32, 1, 1),
            )?;
            let group_d = vd / nk;
            let nprm = DnNormParams {
                d: group_d as u32,
                nv: nk as u32,
                eps: self.desc.eps,
                mode: 1,
                wstride: group_d as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            r.dispatch(
                &p.dn_norm,
                &p.l_attn,
                &[&s.dn_o, &s.dn_z, norm_w, &s.dn_y],
                bytemuck::bytes_of(&nprm),
                ((m * nk) as u32, 1, 1),
            )?;
        }
        self.mm(accel, r, &g.out, &s.dn_y, &s.o, m)?;
        let _ = h;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_layer(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        il: usize,
        (wq, wk, wv, wo): (&InkWRef, &InkWRef, &InkWRef, &InkWRef),
        idx: Option<&NemoIdxDesc>,
        gs: &GpuSeq,
        m: usize,
        pos0: usize,
    ) -> Result<()> {
        let s = &self.s;
        let d = &self.desc;
        let hd = d.head_dim;
        self.mm(accel, r, wq, &s.xn, &s.q, m)?;
        self.mm(accel, r, wk, &s.xn, &s.kn, m)?;
        self.mm(accel, r, wv, &s.xn, &s.vn, m)?;
        let kc = gs.k[il].as_ref().context("missing K cache")?;
        let vc = gs.v[il].as_ref().context("missing V cache")?;
        self.copy(r, &s.kn, kc, m * hd, 0, pos0 * hd)?;
        self.copy(r, &s.vn, vc, m * hd, 0, pos0 * hd)?;
        let long = idx.is_some() && pos0 + m > d.idx_top_k;
        if let Some(ix) = idx {
            let norms = self.layers[il].idx_norms.as_ref().context("indexer norms")?;
            let ik = gs.ik[il].as_ref().context("missing indexer key cache")?;
            let (dim, heads) = (d.idx_dim, d.idx_heads);
            self.mm(accel, r, &ix.attn_k, &s.xn, &s.ik_new, m)?;
            self.ln(r, &s.ik_new, &norms[2], &norms[3], &s.ik_ln, m, dim)?;
            self.copy(r, &s.ik_ln, ik, m * dim, 0, pos0 * dim)?;
            if long {
                self.ln(r, &s.xn, &norms[0], &norms[1], &s.iq_in, m, d.hidden)?;
                self.mm(accel, r, &ix.q_b, &s.iq_in, &s.iq, m)?;
                self.mm(accel, r, &ix.proj, &s.xn, &s.iw, m)?;
                let len = m * heads;
                let g = r.elem_groups(len);
                let wscale = 1.0 / ((dim * heads) as f32).sqrt();
                let sp = ScaleParams { len: len as u32, wg_x: g.0, scale: wscale, cap: 0.0 };
                r.dispatch(
                    &self.base.scale_softcap,
                    &self.base.l_rw,
                    &[&s.iw],
                    bytemuck::bytes_of(&sp),
                    (g.0, g.1, 1),
                )?;
                let stride = pos0 + m;
                let prm = [heads as u32, dim as u32, pos0 as u32, stride as u32];
                r.dispatch(
                    &self.np.idx_score,
                    &self.np.l_idx_score,
                    &[&s.iq, ik, &s.iw, &self.scores],
                    bytemuck::bytes_of(&prm),
                    ((stride as u32).div_ceil(128), m as u32, 1),
                )?;
                let prm = [d.idx_top_k as u32, stride as u32, pos0 as u32, 0u32];
                r.dispatch(
                    &self.np.idx_select,
                    &self.np.l_idx_select,
                    &[&self.scores, &s.sel],
                    bytemuck::bytes_of(&prm),
                    (m as u32, 1, 1),
                )?;
            }
        }
        if long {
            let prm = [d.n_q as u32, hd as u32, pos0 as u32, d.idx_top_k as u32, d.attn_scale.to_bits(), 0, 0, 0];
            r.dispatch(
                &self.np.sparse,
                &self.np.l_sparse,
                &[&s.q, kc, vc, &s.sel, &s.ao],
                bytemuck::bytes_of(&prm),
                (d.n_q as u32, m as u32, 1),
            )?;
        } else {
            self.mimo.attention(
                r,
                (&s.q, kc, vc),
                None,
                &self.dummy,
                &s.ao,
                (d.n_q, 1, hd, hd),
                (m, pos0, 0),
                (d.attn_scale, 1.0),
            )?;
        }
        self.mm(accel, r, wo, &s.ao, &s.o, m)
    }

    /// The squared-ReLU dense FFN or the latent MoE of layer `il` (`cur` = FFN-block input, `sc` = router input).
    fn ffn_layer(&self, accel: &WgpuAccel, r: &mut Rec, inner: &CpuGgufBackend, il: usize, m: usize) -> Result<()> {
        let s = &self.s;
        let h = self.desc.hidden;
        match &self.desc.layers[il].ffn {
            NemoFfnDesc::None => Ok(()),
            NemoFfnDesc::Dense { up, down } => {
                self.mm(accel, r, up, &s.cur, &s.fu, m)?;
                self.relu2c(r, &s.fu, m * up.n_out, &self.dummy_rw, 0)?;
                self.mm(accel, r, down, &s.fu, &s.fo, m)
            }
            NemoFfnDesc::Moe(mx) => {
                let hot = self.moe_hot[il];
                if hot == usize::MAX {
                    self.moe_resident(accel, r, il, mx, m)?;
                } else {
                    self.moe_split(accel, r, inner, il, mx, m, hot)?;
                }
                let lb = &self.layers[il];
                let s = &self.s;
                let rn = lb.routed_norm.as_ref().context("routed norm")?;
                self.rms(accel, r, &s.lat_out, rn, &s.lat_n, m, mx.latent)?;
                self.mm(accel, r, &mx.latent_up, &s.lat_n, &s.fo, m)?;
                self.mm(accel, r, &mx.sh_down, &s.sh_fm, &s.sh_out, m)?;
                self.add(r, &s.fo, &s.sh_out, m * h)?;
                if hot != usize::MAX && m == 1 && !no_eager_submit() {
                    // Start the GPU on this layer's experts now: the host records the following layers (attention,
                    // hyper-connections, the next router) while it runs instead of after it has gone idle.
                    self.flush(accel, r);
                    self.resume(r);
                }
                Ok(())
            }
        }
    }

    /// Routed experts of one layer: up, activation (plus the shared expert's when `with_shared`), down, weighted
    /// combine into `lat_out`. `route` is final; `build_jobs` packs / groups the job tables from it first.
    #[allow(clippy::too_many_arguments)]
    fn moe_routed(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        mx: &NemoMoeDesc,
        m: usize,
        grouped: bool,
        n_exp_ids: usize,
        build_jobs: bool,
        with_shared: bool,
    ) -> Result<()> {
        let s = &self.s;
        let pl = &accel.pipelines;
        let n_slots = m * mx.top_k;
        if build_jobs {
            if grouped {
                let ub = accel.expert_banks.get(&mx.up_exps).context("expert bank")?;
                let db = accel.expert_banks.get(&mx.down_exps).context("expert bank")?;
                self.nemh.group_jobs(
                    r,
                    &s.moe_route,
                    &s.moe_jobs,
                    &s.moe_jobs_dn,
                    &s.moe_args,
                    n_slots,
                    mx.top_k,
                    n_exp_ids,
                    pl.moe.mul_mat_id_groups_for(ub.ty, ub.n_out, ub.n_in, r.max_wg),
                    pl.moe.mul_mat_id_groups_for(db.ty, db.n_out, db.n_in, r.max_wg),
                )?;
            } else {
                for (mode, jobs) in [(0u32, &s.moe_jobs), (1u32, &s.moe_jobs_dn)] {
                    let prm = MoePackJobsParams { n_tokens: m as u32, top_k: mx.top_k as u32, mode, _p: 0 };
                    r.dispatch(
                        &pl.moe.pack_jobs,
                        &pl.moe.layout_ro_rw,
                        &[&s.moe_route, jobs],
                        bytemuck::bytes_of(&prm),
                        ((n_slots as u32).div_ceil(64), 1, 1),
                    )?;
                }
            }
        }
        if with_shared {
            self.mm(accel, r, &mx.sh_up, &s.cur, &s.sh_fm, m)?;
        }
        self.mul_mat_id(accel, r, &mx.up_exps, &s.lat, &s.moe_jobs, &s.moe_fm, n_slots, grouped.then_some(0))?;
        if with_shared {
            self.relu2c(r, &s.sh_fm, m * mx.sh_up.n_out, &s.moe_fm, n_slots * mx.inter)?;
        } else {
            self.relu2c(r, &s.moe_fm, n_slots * mx.inter, &self.dummy_rw, 0)?;
        }
        self.mul_mat_id(accel, r, &mx.down_exps, &s.moe_fm, &s.moe_jobs_dn, &s.moe_fd, n_slots, grouped.then_some(16))?;
        self.nemh.finish(r, &s.moe_fd, &s.moe_route, None, &self.dummy, &s.lat_out, m, mx.latent, mx.top_k)
    }

    /// Every expert resident: router + job tables in one dispatch, then the routed experts.
    fn moe_resident(&self, accel: &WgpuAccel, r: &mut Rec, il: usize, mx: &NemoMoeDesc, m: usize) -> Result<()> {
        let s = &self.s;
        let n_slots = m * mx.top_k;
        let grouped = m > 1 && n_slots as u32 <= r.max_wg && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();
        self.mm(accel, r, &mx.router, &s.sc, &s.moe_logits, m)?;
        self.mm(accel, r, &mx.latent_down, &s.sc, &s.lat, m)?;
        let bias = self.layers[il].router_bias.as_ref().context("router bias")?;
        self.nemh.route_jobs(
            r,
            &self.route_params(mx, m),
            &s.moe_logits,
            bias,
            &s.moe_route,
            &s.moe_jobs,
            &s.moe_jobs_dn,
            m,
        )?;
        if grouped {
            // The job tables exist already; only the grouping needs rebuilding from the route.
            self.moe_routed(accel, r, mx, m, true, mx.n_experts, true, true)
        } else {
            self.moe_routed(accel, r, mx, m, false, mx.n_experts, false, true)
        }
    }

    fn route_params(&self, mx: &NemoMoeDesc, m: usize) -> MoeRouteParams {
        MoeRouteParams {
            n_tokens: m as u32,
            n_experts: mx.n_experts as u32,
            top_k: mx.top_k as u32,
            use_sigmoid: 1,
            norm_weights: 1,
            has_bias: 1,
            weights_scale: self.desc.expert_weights_scale,
            _p: 0,
        }
    }

    /// End the open compute pass and submit what was recorded so far; a fresh encoder takes over.
    fn flush(&self, accel: &WgpuAccel, r: &mut Rec) {
        r.pass = None;
        let done = std::mem::replace(
            r.enc(),
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nemo_forward_seg") }),
        );
        crate::profile::submit(&accel.queue, done.finish());
    }

    fn resume(&self, r: &mut Rec) {
        let pass = r
            .enc()
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nemo_forward_seg"),
                timestamp_writes: None,
            })
            .forget_lifetime();
        r.pass = Some(pass);
    }

    /// A layer whose banks hold only `hot` experts: route on the GPU, read the picks back, let the expert arena copy
    /// the missing experts into slots (GPU-only policy: extra waves instead of CPU compute), then run the experts.
    #[allow(clippy::too_many_arguments)]
    fn moe_split(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        inner: &CpuGgufBackend,
        il: usize,
        mx: &NemoMoeDesc,
        m: usize,
        hot: usize,
    ) -> Result<()> {
        let s = &self.s;
        let pl = &accel.pipelines;
        let n_slots = m * mx.top_k;
        let grouped = m > 1 && n_slots as u32 <= r.max_wg && std::env::var_os("TLLM_WGPU_NO_MOE_GROUPING").is_none();
        self.mm(accel, r, &mx.router, &s.sc, &s.moe_logits, m)?;
        self.mm(accel, r, &mx.latent_down, &s.sc, &s.lat, m)?;
        let bias = self.layers[il].router_bias.as_ref().context("router bias")?;
        r.dispatch(
            &pl.moe.route,
            &pl.layout_ro_ro_rw,
            &[&s.moe_logits, bias, &s.moe_route],
            bytemuck::bytes_of(&self.route_params(mx, m)),
            (m as u32, 1, 1),
        )?;
        r.pass = None;
        r.enc().copy_buffer_to_buffer(&s.moe_route, 0, &s.staging_seg, 0, (n_slots * 2 * 4) as u64);
        self.flush(accel, r);
        let host_turn = crate::profile::scope(crate::profile::Bucket::HostTurn);
        let mut route = read_seg(&accel.device, &s.staging_seg, n_slots * 2, 0, 0)?.route;
        let banks = [&mx.up_exps, &mx.down_exps];
        let ro = arena_route(&self.moe_cache, il, hot, &mut route, mx.top_k, &banks, inner, accel)?;
        anyhow::ensure!(
            ro.cold.is_empty(),
            "NemoChonk: experts outside the VRAM arena would run on the CPU (unset TLLM_EXPERT_CPU_OVERLAP)"
        );
        accel.queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&route));
        drop(host_turn);
        self.resume(r);
        self.moe_routed(accel, r, mx, m, grouped, hot, true, true)?;
        if !ro.waves.is_empty() {
            // More distinct experts than slots: keep this wave's output, then copy the next group in (the GPU waits
            // for it) and run it, summing the partial combines.
            self.copy(r, &s.lat_out, &s.lat_acc, m * mx.latent, 0, 0)?;
            for wave in &ro.waves {
                self.flush(accel, r);
                let _host_turn = crate::profile::scope(crate::profile::Bucket::HostTurn);
                arena_wave_load(&self.moe_cache, wave, &banks, inner, accel)?;
                accel.queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&wave.route));
                drop(_host_turn);
                self.resume(r);
                self.moe_routed(accel, r, mx, m, grouped, hot, true, false)?;
                self.add(r, &s.lat_acc, &s.lat_out, m * mx.latent)?;
            }
            self.copy(r, &s.lat_acc, &s.lat_out, m * mx.latent, 0, 0)?;
        }
        Ok(())
    }

    /// Pipeline names for the kernel profiler (`TLLM_WGPU_PROFILE=kernels`).
    fn kernel_names(&self, accel: &WgpuAccel) -> std::collections::HashMap<usize, String> {
        let mut out = std::collections::HashMap::new();
        self.base.names(&mut out);
        self.np.names(&mut out);
        self.mimo.names(&mut out);
        self.nemh.names(&mut out);
        self.dory.names(&mut out);
        crate::gpu_decode::base_kernel_names(&accel.pipelines, &mut out);
        out
    }

    /// Record one whole forward of `m` tokens at `pos0` into `r`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        accel: &WgpuAccel,
        r: &mut Rec,
        inner: &CpuGgufBackend,
        gs: &GpuSeq,
        m: usize,
        pos0: usize,
        logit_rows: usize,
        all_logits: bool,
        ck_on: bool,
    ) -> Result<()> {
        let s = &self.s;
        let d = &self.desc;
        let h = d.hidden;
        let g = r.elem_groups(m * h);
        let prm = [(m * h) as u32, h as u32, g.0, 0];
        r.dispatch(&self.np.expand, &self.np.l_expand, &[&s.x, &s.streams], bytemuck::bytes_of(&prm), (g.0, g.1, 1))?;
        let mut pending: Option<Pending> = None;
        for (il, l) in d.layers.iter().enumerate() {
            let lb = &self.layers[il];
            let base = il * LAYER_HC;
            let is_moe = matches!(l.ffn, NemoFfnDesc::Moe(_));
            let attn_read = HcRead { r_off: base, norm: &lb.attn_norm, out: &s.xn };
            let sc_read = lb.pre_exp_norm.as_ref().filter(|_| is_moe).map(|n| HcRead {
                r_off: base + 2 * HC_FLOATS,
                norm: n,
                out: &s.sc,
            });
            self.hc(r, pending.as_ref(), [Some(&attn_read), sc_read.as_ref()], 0, m)?;
            match &l.mix {
                NemoMixDesc::Gdp(gd) => self.gdp_layer(accel, r, il, gd, gs, m, ck_on)?,
                NemoMixDesc::Attn { wq, wk, wv, wo, idx } => {
                    self.attn_layer(accel, r, il, (wq, wk, wv, wo), idx.as_deref(), gs, m, pos0)?
                }
            }
            pending = Some(Pending { upd: &s.o, w_off: base });
            if let (Some(fnorm), Some(_)) = (&lb.ffn_norm, &l.hc_ffn) {
                let ffn_read = HcRead { r_off: base + HC_FLOATS, norm: fnorm, out: &s.cur };
                self.hc(r, pending.as_ref(), [Some(&ffn_read), None], 0, m)?;
                self.ffn_layer(accel, r, inner, il, m)?;
                pending = Some(Pending { upd: &s.fo, w_off: base + HC_FLOATS });
            }
        }
        // Head read of the last token (or of every row when all rows need logits).
        let head = HcRead { r_off: self.head_off, norm: &self.out_norm, out: &s.xf };
        let (tok0, n_tok) = if all_logits { (0, m) } else { (m - 1, 1) };
        self.hc(r, pending.as_ref(), [Some(&head), None], tok0, n_tok)?;
        if logit_rows == 0 {
            return Ok(());
        }
        let lm = &d.lm_head;
        let single = accel.gpu_weight(&lm.name).context("LM head")?.chunks.len() == 1;
        if all_logits && single {
            return self.mm(accel, r, lm, &s.xf, &s.logits, logit_rows);
        }
        if !all_logits {
            self.copy(r, &s.xf, &s.xf_one, h, (m - 1) * h, 0)?;
            return self.mm(accel, r, lm, &s.xf_one, &s.logits, 1);
        }
        for ri in 0..logit_rows {
            self.copy(r, &s.xf, &s.xf_one, h, ri * h, 0)?;
            self.mm(accel, r, lm, &s.xf_one, &s.logits_one, 1)?;
            self.copy(r, &s.logits_one, &s.logits, d.vocab, 0, ri * d.vocab)?;
        }
        Ok(())
    }

    /// Host side of one chunk: stage inputs, record, submit, read the logits back.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_chunk(
        &mut self,
        inner: &mut CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_logits: bool,
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<Vec<Vec<f32>>> {
        let m = tokens.len();
        let vocab = self.desc.vocab;
        let x = inner.nemo_embed(tokens, overrides)?;
        let logit_rows = if !need_logits {
            0
        } else if all_logits {
            m
        } else {
            1
        };
        let sample_req =
            if logit_rows == 1 && !all_logits && self.sampler.is_some() { self.sample_req.take() } else { None };
        self.ensure_scratch(accel, m, logit_rows);
        self.ensure_seq(accel, seq, start_pos + m)?;
        if self.desc.idx_top_k > 0 && start_pos + m > self.desc.idx_top_k {
            let stride = start_pos + m;
            if self.score_stride * m < stride * m || self.scores.size() < (m * stride * 4) as u64 {
                self.scores = scratch_buf(device_of(accel), "nemo_scores", m * stride);
            }
            self.score_stride = stride;
        }
        let has_gdp = self.gdp_dims.iter().any(Option::is_some);
        let ck_on = all_logits && has_gdp && self.ensure_ck(accel, seq, m + 1);
        self.moe_cache.lock().unwrap_or_else(|e| e.into_inner()).stats.tokens += m as u64;
        let queue = &accel.queue;
        let device = &accel.device;
        let (reset, restore) = {
            let gs = self.seqs.get_mut(&seq).context("sequence state")?;
            if gs.len < start_pos {
                bail!("NemoChonk GPU state is at {} but the batch starts at {start_pos}", gs.len);
            }
            gs.len = start_pos;
            let r = (gs.reset, gs.restore);
            gs.reset = false;
            gs.restore = None;
            r
        };
        queue.write_buffer(&self.s.x, 0, bytemuck::cast_slice(&x));
        let max_wg = accel.pipelines.max_workgroups_per_dim;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nemo_forward") });
        {
            let gs = self.seqs.get(&seq).context("sequence state")?;
            for (il, dd) in self.gdp_dims.iter().enumerate() {
                let (Some(dd), Some(sb), Some(cb)) = (dd, gs.s[il].as_ref(), gs.conv[il].as_ref()) else { continue };
                let (sbytes, cbytes) = ((dd.state_floats * 4) as u64, (dd.conv_floats * 4) as u64);
                if reset {
                    enc.clear_buffer(sb, 0, None);
                    enc.clear_buffer(cb, 0, None);
                }
                if let (Some(slot), Some(Some(cks)), Some(Some(ckc))) = (restore, gs.ck_s.get(il), gs.ck_conv.get(il)) {
                    enc.copy_buffer_to_buffer(cks, slot as u64 * sbytes, sb, 0, sbytes);
                    enc.copy_buffer_to_buffer(ckc, slot as u64 * cbytes, cb, 0, cbytes);
                }
                if ck_on {
                    if let (Some(Some(cks)), Some(Some(ckc))) = (gs.ck_s.get(il), gs.ck_conv.get(il)) {
                        enc.copy_buffer_to_buffer(sb, 0, cks, 0, sbytes);
                        enc.copy_buffer_to_buffer(cb, 0, ckc, 0, cbytes);
                    }
                }
            }
        }
        let gs = self.seqs.remove(&seq).context("sequence state")?;
        let pass = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("nemo_forward"), timestamp_writes: None })
            .forget_lifetime();
        let timer = if crate::profile::kernels_enabled() {
            crate::profile::GpuTimer::new(device, queue, self.kernel_names(accel))
        } else {
            None
        };
        let mut r =
            Rec { device, queue, params: &self.params, pass: Some(pass), slot: 0, max_wg, enc: Some(enc), timer };
        let rec = self.record(accel, &mut r, &*inner, &gs, m, start_pos, logit_rows, all_logits, ck_on);
        r.pass = None;
        let mut enc = r.enc.take().context("encoder")?;
        let mut gpu_timer = r.timer.take();
        let prof_buf = gpu_timer.as_ref().and_then(|t| t.resolve(device, &mut enc));
        if let Err(e) = rec {
            self.seqs.insert(seq, gs);
            return Err(e);
        }
        let s = &self.s;
        if let (Some(req), Some(sampler)) = (&sample_req, &self.sampler) {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("nemo_sample"), timestamp_writes: None })
                .forget_lifetime();
            sampler.encode(device, queue, &mut pass, &s.logits, req);
        }
        let n_rows = if sample_req.is_some() { 0 } else { logit_rows };
        if n_rows > 0 {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (n_rows * vocab * 4) as u64);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.copy_out(&mut enc);
        }
        crate::profile::submit(queue, enc.finish());
        let (stx, srx) = std::sync::mpsc::channel();
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.map_async(move |res| {
                let _ = stx.send(res);
            });
        }
        let mut gs = gs;
        gs.len = start_pos + m;
        gs.rec_len = start_pos + m;
        gs.hist.truncate(start_pos);
        gs.hist.extend_from_slice(tokens);
        gs.ck = ck_on.then_some((start_pos, m + 1));
        self.seqs.insert(seq, gs);
        let logits =
            if n_rows > 0 { Some(read_staging(device, &self.s.staging_logits, n_rows * vocab)?) } else { None };
        if let (Some(t), Some(buf)) = (gpu_timer.take(), prof_buf) {
            // Greedy sampling reads no logits, so nothing has polled the device yet.
            crate::profile::wait(device);
            t.collect(device, &buf);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            // With on-GPU sampling there is no logits readback to drive the device, so poll here or the map
            // callback never fires and this blocks forever.
            crate::profile::wait(device);
            srx.recv().context("wgpu map channel closed")?.context("mapping sample record")?;
            self.sample_out = Some(sampler.finish_read());
        }
        Ok(logits.map(|raw| raw.chunks_exact(vocab).map(|c| c.to_vec()).collect()).unwrap_or_default())
    }
}

fn device_of(accel: &WgpuAccel) -> &wgpu::Device {
    &accel.device
}
