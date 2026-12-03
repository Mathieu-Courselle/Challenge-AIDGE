# Block design PYNQ-Z2 : processeur Zynq-7000 (PS7) <-> design LoCod.
#
#   PS7 M_AXI_GP0 (AXI3, 32 bits) --ic_gp0--> port M_AXI_GP0 (AXI4)  -> registres LoCod @ 0x43C00000
#   port S_AXI_HP0 (AXI4, 64 bits) --ic_hp0--> PS7 S_AXI_HP0 (AXI3)  -> DDR (512 Mo @ 0x00000000)
#
# Les axi_interconnect 1x1 font la conversion AXI3 <-> AXI4 (le PS7 ne parle qu'AXI3).
# Horloge FCLK_CLK0 = 100 MHz (= FPGA_FREQ_HZ de pynqz2_defs.h).

set bd_name bd_soc_wrapper_pynqz2
create_bd_design $bd_name

# Processeur
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7
set_property -dict [ list \
    CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41K256M16 RE-125} \
    CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {16 Bit} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
    CONFIG.PCW_EN_RST0_PORT {1} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
] [get_bd_cells ps7]

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset system_reset

create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect ic_gp0
set_property CONFIG.NUM_MI {1} [get_bd_cells ic_gp0]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect ic_hp0
set_property CONFIG.NUM_MI {1} [get_bd_cells ic_hp0]

# Ports externes (vus par top_pynqz2.vhd)
create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 M_AXI_GP0
set_property -dict [ list \
    CONFIG.ADDR_WIDTH {32} \
    CONFIG.DATA_WIDTH {32} \
    CONFIG.HAS_REGION {0} \
    CONFIG.NUM_READ_OUTSTANDING {8} \
    CONFIG.NUM_WRITE_OUTSTANDING {8} \
    CONFIG.PROTOCOL {AXI4} \
] [get_bd_intf_ports M_AXI_GP0]

create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_AXI_HP0
set_property -dict [ list \
    CONFIG.ADDR_WIDTH {32} \
    CONFIG.ARUSER_WIDTH {0} \
    CONFIG.AWUSER_WIDTH {0} \
    CONFIG.BUSER_WIDTH {0} \
    CONFIG.DATA_WIDTH {64} \
    CONFIG.HAS_BRESP {1} \
    CONFIG.HAS_BURST {1} \
    CONFIG.HAS_CACHE {1} \
    CONFIG.HAS_LOCK {1} \
    CONFIG.HAS_PROT {1} \
    CONFIG.HAS_QOS {1} \
    CONFIG.HAS_REGION {0} \
    CONFIG.HAS_RRESP {1} \
    CONFIG.HAS_WSTRB {1} \
    CONFIG.ID_WIDTH {6} \
    CONFIG.MAX_BURST_LENGTH {256} \
    CONFIG.NUM_READ_OUTSTANDING {8} \
    CONFIG.NUM_WRITE_OUTSTANDING {8} \
    CONFIG.PROTOCOL {AXI4} \
    CONFIG.READ_WRITE_MODE {READ_WRITE} \
    CONFIG.RUSER_WIDTH {0} \
    CONFIG.WUSER_WIDTH {0} \
] [get_bd_intf_ports S_AXI_HP0]

create_bd_port -dir O -type clk pl_clk0
set_property CONFIG.ASSOCIATED_BUSIF {M_AXI_GP0:S_AXI_HP0} [get_bd_ports pl_clk0]
create_bd_port -dir O -from 0 -to 0 -type rst peripheral_aresetn

# Broches fixes du PS (DDR, MIO) : sorties vers le top
make_bd_intf_pins_external [get_bd_intf_pins ps7/DDR]
make_bd_intf_pins_external [get_bd_intf_pins ps7/FIXED_IO]
set_property name DDR [get_bd_intf_ports DDR_0]
set_property name FIXED_IO [get_bd_intf_ports FIXED_IO_0]

# Bus AXI
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0] [get_bd_intf_pins ic_gp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ic_gp0/M00_AXI] [get_bd_intf_ports M_AXI_GP0]
connect_bd_intf_net [get_bd_intf_ports S_AXI_HP0] [get_bd_intf_pins ic_hp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ic_hp0/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]

# Horloge
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_ports pl_clk0] \
    [get_bd_pins ps7/M_AXI_GP0_ACLK] [get_bd_pins ps7/S_AXI_HP0_ACLK] \
    [get_bd_pins system_reset/slowest_sync_clk] \
    [get_bd_pins ic_gp0/ACLK] [get_bd_pins ic_gp0/S00_ACLK] [get_bd_pins ic_gp0/M00_ACLK] \
    [get_bd_pins ic_hp0/ACLK] [get_bd_pins ic_hp0/S00_ACLK] [get_bd_pins ic_hp0/M00_ACLK]

# Resets
connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins system_reset/ext_reset_in]
connect_bd_net [get_bd_pins system_reset/interconnect_aresetn] \
    [get_bd_pins ic_gp0/ARESETN] [get_bd_pins ic_hp0/ARESETN]
connect_bd_net [get_bd_pins system_reset/peripheral_aresetn] [get_bd_ports peripheral_aresetn] \
    [get_bd_pins ic_gp0/S00_ARESETN] [get_bd_pins ic_gp0/M00_ARESETN] \
    [get_bd_pins ic_hp0/S00_ARESETN] [get_bd_pins ic_hp0/M00_ARESETN]

# Adresses (REG_AXI_ADDR et DDR de pynqz2_defs.h)
assign_bd_address -offset 0x43C00000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7/Data] [get_bd_addr_segs M_AXI_GP0/Reg] -force
assign_bd_address -offset 0x00000000 -range 0x20000000 -target_address_space [get_bd_addr_spaces S_AXI_HP0] [get_bd_addr_segs ps7/S_AXI_HP0/HP0_DDR_LOWOCM] -force

validate_bd_design
save_bd_design
