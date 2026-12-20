terraform {
  required_providers {
    yandex = { source = "yandex-cloud/yandex" }
  }
}
variable "name" { type = string }
variable "zones" { type = list(string) }
variable "admin_cidr" { type = string }
resource "yandex_vpc_network" "main" { name = var.name }
resource "yandex_vpc_subnet" "main" {
  for_each       = toset(var.zones)
  name           = "${var.name}-${each.key}"
  zone           = each.key
  network_id     = yandex_vpc_network.main.id
  v4_cidr_blocks = [cidrsubnet("10.10.0.0/16", 8, index(var.zones, each.key))]
}
resource "yandex_vpc_security_group" "k8s" {
  name       = "${var.name}-k8s"
  network_id = yandex_vpc_network.main.id
  ingress {
    protocol = "ANY"
    predefined_target = "self_security_group"
    from_port = 0
    to_port = 65535
  }
  ingress {
    protocol = "TCP"
    predefined_target = "loadbalancer_healthchecks"
    from_port = 0
    to_port = 65535
  }
  ingress {
    protocol = "ANY"
    v4_cidr_blocks = ["10.96.0.0/16", "10.112.0.0/16"]
    from_port = 0
    to_port = 65535
  }
  ingress {
    protocol = "ICMP"
    v4_cidr_blocks = ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
  }
  ingress {
    protocol = "TCP"
    v4_cidr_blocks = [var.admin_cidr]
    port = 443
  }
  ingress {
    protocol = "TCP"
    v4_cidr_blocks = [var.admin_cidr]
    port = 6443
  }
  ingress {
    protocol = "TCP"
    v4_cidr_blocks = [var.admin_cidr]
    from_port = 30000
    to_port = 32767
  }
  egress {
    protocol = "ANY"
    v4_cidr_blocks = ["0.0.0.0/0"]
    from_port = 0
    to_port = 65535
  }
}
output "network_id" { value = yandex_vpc_network.main.id }
output "subnet_ids" { value = { for z, s in yandex_vpc_subnet.main : z => s.id } }
output "sg_id" { value = yandex_vpc_security_group.k8s.id }
