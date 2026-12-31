{{/* Common names, labels and derived values. */}}
{{- define "pot.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "pot.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name (include "pot.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "pot.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "pot.labels" -}}
helm.sh/chart: {{ include "pot.chart" . }}
app.kubernetes.io/name: {{ include "pot.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end -}}

{{- define "pot.selectorLabels" -}}
app.kubernetes.io/name: {{ include "pot.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "pot.image" -}}
{{- printf "%s:%s" .Values.image.repository (.Values.image.tag | default .Chart.AppVersion) -}}
{{- end -}}

{{/* Where the translator should reach Ollama from. */}}
{{- define "pot.ollamaHost" -}}
{{- if .Values.ollama.enabled -}}
http://{{ include "pot.fullname" . }}-ollama:11434
{{- else -}}
{{- .Values.ollama.externalHost -}}
{{- end -}}
{{- end -}}
