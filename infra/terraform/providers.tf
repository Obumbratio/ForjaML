provider "google" {
  project = var.project_id
  region  = var.region

  default_labels = {
    app        = "forjaml"
    env        = var.env
    managed_by = "terraform"
  }
}
