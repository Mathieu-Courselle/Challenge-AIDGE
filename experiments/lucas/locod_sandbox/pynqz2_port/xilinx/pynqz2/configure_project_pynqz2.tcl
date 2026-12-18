# Configuration du projet Vivado LoCod pour la carte PYNQ-Z2 (Zynq-7020).
# Ecrit pour aidge_project : le support PYNQ-Z2 de locod-fpga n'est pas public.
# Source par generate_vivado_project.tcl (dossier courant : locod-fpga/xilinx).

set_property part xc7z020clg400-1 [current_project]
set_property default_lib work [current_project]
set_property target_language VHDL [current_project]


add_files {	pynqz2/src/top_pynqz2.vhd }


set_property top top_pynqz2 [current_fileset]


# Implementation plus poussee pour tenir 100 MHz quand le FPGA est bien rempli
# (codeur Balle, 4 accelerateurs : WNS -0,12 ns sans ces options, chemin domine par le routage)
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]


# Strategie encore plus poussee, seulement si la variable d'environnement LOCOD_VIVADO_POUSSE existe
# (codeur q8 elague a 128 canaux, accelerateur unique : BRAM presque pleine, routage difficile).
# Sans la variable, rien ne change (constructions q3 identiques).
if {[info exists ::env(LOCOD_VIVADO_POUSSE)]} {
    puts "LOCOD_VIVADO_POUSSE : directives de synthese et d'implementation renforcees"
    set_property STEPS.SYNTH_DESIGN.ARGS.DIRECTIVE PerformanceOptimized [get_runs synth_1]
    set_property STEPS.SYNTH_DESIGN.ARGS.RETIMING true [get_runs synth_1]
    set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE Explore [get_runs impl_1]
    set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE ExtraTimingOpt [get_runs impl_1]
    set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
}


source pynqz2/scripts/create_bd_soc_wrapper_pynqz2.tcl
