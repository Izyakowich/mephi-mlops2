terraform {
  required_providers {
    yandex = { source = "yandex-cloud/yandex" }
  }
}
variable "folder_id" { type = string }
variable "name" { type = string }
resource "yandex_logging_group" "audit" {
  name = "${var.name}-audit"
  folder_id = var.folder_id
  retention_period = "168h"
}
output "log_group_id" { value = yandex_logging_group.audit.id }
