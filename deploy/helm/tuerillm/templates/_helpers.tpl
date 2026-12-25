{{- define "tuerillm.fullname" -}}{{ .Release.Name | trunc 63 | trimSuffix "-" }}{{- end -}}
{{- define "tuerillm.labels" -}}
app.kubernetes.io/name: tuerillm
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end -}}
{{- define "tuerillm.selector" -}}
app.kubernetes.io/name: tuerillm
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
{{- define "tuerillm.keySecret" -}}{{ default (printf "%s-keys" (include "tuerillm.fullname" .)) .Values.existingKeySecret }}{{- end -}}
{{- define "tuerillm.pvc" -}}{{ default (printf "%s-models" (include "tuerillm.fullname" .)) .Values.models.persistence.existingClaim }}{{- end -}}
