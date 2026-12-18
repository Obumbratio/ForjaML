variable "project_id" {
  description = "ID del proyecto de Google Cloud donde se despliega ForjaML."
  type        = string
}

variable "region" {
  description = "Región de Google Cloud para los recursos."
  type        = string
  default     = "us-central1"
}

variable "env" {
  description = "Entorno de despliegue: solo 'dev' o 'prod'."
  type        = string

  validation {
    condition     = contains(["dev", "prod"], var.env)
    error_message = "La variable env debe ser exactamente 'dev' o 'prod'."
  }
}

variable "github_repository" {
  description = "Repositorio de GitHub (owner/repo) autorizado para Workload Identity."
  type        = string
  default     = "Obumbratio/ForjaML"
}

variable "github_repository_owner_id" {
  description = "ID numérico del propietario del repositorio en GitHub."
  type        = string
  default     = "193641733"
}

variable "container_image" {
  description = "Imagen inicial del contenedor Cloud Run; después la actualiza CI."
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello"
}

variable "min_instances" {
  description = "Número mínimo de instancias activas de Cloud Run."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Número máximo de instancias de Cloud Run."
  type        = number
  default     = 1
}

variable "cpu" {
  description = "Asignación de CPU por instancia de Cloud Run."
  type        = string
  default     = "1"
}

variable "memory" {
  description = "Asignación de memoria por instancia de Cloud Run."
  type        = string
  default     = "1Gi"
}

variable "prediction_threshold" {
  description = "Umbral de probabilidad para clasificar churn (FORJAML_THRESHOLD)."
  type        = number
  default     = 0.5
}

variable "log_level" {
  description = "Nivel de logging de la API (FORJAML_LOG_LEVEL)."
  type        = string
  default     = "INFO"
}

variable "model_prefix" {
  description = "Prefijo dentro del bucket GCS donde vive el modelo actual."
  type        = string
  default     = "models/forjaml-churn/current"
}
