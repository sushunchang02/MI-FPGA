set_property PACKAGE_PIN AV40 [get_ports CPU_RESET]
set_property PACKAGE_PIN AU33 [get_ports USB_UART_RX]
set_property PACKAGE_PIN AU36 [get_ports USB_UART_TX]
set_property PACKAGE_PIN AM39 [get_ports GPIO_LED_0]
set_property PACKAGE_PIN AN39 [get_ports GPIO_LED_1]
set_property IOSTANDARD LVCMOS18 [get_ports {CPU_RESET USB_UART_RX USB_UART_TX GPIO_LED_0 GPIO_LED_1}]
# Asynchronous inputs enter explicit two-flop synchronizers; UART outputs have no external synchronous clock.
set_false_path -from [get_ports {CPU_RESET USB_UART_RX}]
set_false_path -to [get_ports {USB_UART_TX GPIO_LED_0 GPIO_LED_1}]

# UG885 v1.8 Table1-3/page14 and Figure1-37/page79: configuration bank0 uses1.8V.
# UG912 CFGBVS: GND selects1.8V configuration-bank operation.
set_property CFGBVS GND [current_design]
set_property CONFIG_VOLTAGE 1.8 [current_design]
