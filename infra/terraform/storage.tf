# Bucket GCS para los artefactos del modelo consumidos por Cloud Run (FORJAML_MODEL_URI).
# Se usa la región us-central1 (y clase STANDARD) porque entra dentro del free tier de GCS.
resource "google_storage_bucket" "models" {
  name          = "${var.project_id}-forjaml-${var.env}"
  location      = upper(var.region)
  storage_class = "STANDARD"

  # Control de acceso uniforme mediante IAM y bloqueo explícito de acceso público.
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # Permite destruir el bucket en dev durante pruebas, pero protege prod contra borrado accidental.
  force_destroy = !local.is_prod

  # El versionado conserva copias anteriores de los artefactos para poder hacer rollback rápido.
  versioning {
    enabled = true
  }

  # Limpia versiones archivadas (no actuales) cuando existan más de 3 versiones más nuevas,
  # acotando el espacio usado en GCS sin perder historial reciente de rollback.
  lifecycle_rule {
    condition {
      num_newer_versions = 3
      with_state         = "ARCHIVED"
    }

    action {
      type = "Delete"
    }
  }

  depends_on = [google_project_service.required]
}
