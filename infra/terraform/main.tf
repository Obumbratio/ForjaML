locals {
  name_suffix  = var.env
  service_name = "forjaml-api-${var.env}"
  is_prod      = var.env == "prod"
}
