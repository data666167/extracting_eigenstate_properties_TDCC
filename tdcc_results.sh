#!/bin/bash

python3 -m fermions.tdcc_results
python3 -m fermions.tdcc_thermofield_results
python3 -m fermions.tdcc_tnoe_results
python3 -m bosons.tdcc_1d_results
python3 -m bosons.tdcc_2d_results
python3 -m bosons.tdcc_2d_thermofield_results
python3 -m bosons.tdcc_2d_tnoe_results
python3 -m boltzman.tdcc_thermofield_results
python3 -m boltzman.tdcc_tnoe_results