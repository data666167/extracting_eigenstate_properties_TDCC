#!/bin/bash

# fermions
## regular 
python3 -m fermions.tdcc_results 
### "./fermions/results/Regular_time_prop_{n_el}_{time}.csv"

## tnoe uniform state
python3 -m fermions.tdcc_tnoe_uniform_reference_results
### "./fermions/results/Tnoe_time_prop_{n_el}_{time}.csv"

## tnoe non uniform
python3 -m fermions.tdcc_tnoe_non_uniform_reference_results
### ./fermions/results/Tnoe_time_prop_{n_el}_{time}_beta_{beta}.csv

## thermofield uniform 
python3 -m fermions.tdcc_thermofield_uniform_results
### ./fermions/results/Thermofield_time_prop_{n_el}_{time}.csv

## thermofield non uniform
python3 -m fermions.tdcc_thermofield_non_uniform_results 
### ./fermions/results/Thermofield_time_prop_{n_el}_{time}_beta_{beta}.csv

## tnoe non uniform initial temperature
python3 -m fermions.tdcc_tnoe_non_uniform_reference_thermal_initial_density_results
### ./fermions/results/Tnoe_time_prop_{n_el}_{time}_beta_{beta}_inittemp_{init_temp}.csv

## arbitrary initial density matrix test for demonstration only 
### fermions/tdcc_thermofield_non_uniform_arbitrary_initial_density_test
## Thermal results plotting 


# bosons 
## 1D results
python3 -m bosons.tdcc_1d_results
### ./bosons/results/Regular_1d_time_prop_{time}.csv

## 2D results 
python3 -m bosons.tdcc_2d_results
### ./bosons/results/Regular_2d_time_prop_{time}.csv

## tnoe uniform
python3 -m bosons.tdcc_2d_tnoe_uniform_results
### ./bosons/results/Tnoe_2d_time_prop_{time}_f{tnoe_scalar}.csv

## tnoe non uniform 
python3 -m bosons.tdcc_2d_tnoe_non_uniform_reference_results
### ./bosons/results/Tnoe_2d_time_prop_{time}_beta_{temp}.csv"

## thermofield 
python3 -m bosons.tdcc_2d_thermofield_results
### ./bosons/results/Thermofield_2d_time_prop_{time}_beta_{beta}.csv"

## physical hamiltonian approximation tnoe
python3 -m bosons.tdcc_2d_harmonic_ham_tnoe_non_uniform_reference_results_init_DHO_approx_test
### ./bosons/results/Tnoe_2d_time_prop_harmonic_hamiltonian_{time}_beta_{temp}_init_DHO_{int(beta_range[-1])}_approx.csv

## Thermal results plotting

# boltzman 
# tnoe 
python3 -m boltzman.tdcc_tnoe_results
# thermofield 
python3 -m boltzman.tdcc_thermofield_results

# table results 
python3 -m fermions.results.table_maker
python3 -m bosons.results.table_maker
python3 -m boltzman.results.table_maker
