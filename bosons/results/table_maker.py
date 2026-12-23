import pandas as pd 

# 1d tdcc
tdcc_1d_100 = pd.read_csv('bosons/results/Regular_1d_time_prop_100.csv')
tdcc_1d_1000 = pd.read_csv('bosons/results/Regular_1d_time_prop_1000.csv')
tdcc_1d_10000 = pd.read_csv('bosons/results/Regular_1d_time_prop_10000.csv')

tdcc_1d_ground_state = {'100 fs':tdcc_1d_100['eigenvalue: -2.0000000000000004'],
'1000 fs':tdcc_1d_1000['eigenvalue: -2.0000000000000004'],
'10000 fs':tdcc_1d_10000['eigenvalue: -2.0000000000000004']
}
tdcc_1d_2nd_excited_state = {'100 fs':tdcc_1d_100['eigenvalue: 2.0'],
'1000 fs':tdcc_1d_1000['eigenvalue: 2.0'],
'10000 fs':tdcc_1d_10000['eigenvalue: 2.0']}

# 2d tdcc
tdcc_2d_100 = pd.read_csv('bosons/results/Regular_2d_time_prop_100.csv')
tdcc_2d_1000 = pd.read_csv('bosons/results/Regular_2d_time_prop_1000.csv')
tdcc_2d_10000 = pd.read_csv('bosons/results/Regular_2d_time_prop_10000.csv')

tdcc_2d_merged = tdcc_2d_100.merge(tdcc_2d_1000,on='exact energy',suffixes=(' 100 fs',' 1000 fs'))
tdcc_2d_10000 = tdcc_2d_10000.rename(columns={c: f'{c} 10000 fs' for c in tdcc_2d_10000.columns if c != 'exact energy'})
tdcc_2d_merged = tdcc_2d_merged.merge(tdcc_2d_10000,on='exact energy')
tdcc_2d_merged = tdcc_2d_merged.sort_values(by='exact energy')

## T_1 error 
tdcc_2d_T_1_error = {
    'Exact energy':tdcc_2d_merged['exact energy'],
    '100 fs':tdcc_2d_merged['OPT Max t1 error 100 fs'],
    '1000 fs':tdcc_2d_merged['OPT Max t1 error 1000 fs'],
    '10000 fs':tdcc_2d_merged['OPT Max t1 error 10000 fs'],
}
## T_2 error 
tdcc_2d_T_2_error = {
    'Exact energy':tdcc_2d_merged['exact energy'],
    '100 fs':tdcc_2d_merged['OPT Max t2 error 100 fs'],
    '1000 fs':tdcc_2d_merged['OPT Max t2 error 1000 fs'],
    '10000 fs':tdcc_2d_merged['OPT Max t2 error 10000 fs'],
}
## CC error
tdcc_2d_CC_error = {
    'Exact energy':tdcc_2d_merged['exact energy'],
    '100 fs':tdcc_2d_merged['OPT CC_energy error 100 fs'],
    '1000 fs':tdcc_2d_merged['OPT CC_energy error 1000 fs'],
    '10000 fs':tdcc_2d_merged['OPT CC_energy error 10000 fs'],
}

## retrieved energy error
tdcc_2d_opt_error = {
    'Exact energy':tdcc_2d_merged['exact energy'],
    '100 fs':tdcc_2d_merged['OPT Retrieved energy error 100 fs'],
    '1000 fs':tdcc_2d_merged['OPT Retrieved energy error 1000 fs'],
    '10000 fs':tdcc_2d_merged['OPT Retrieved energy error 10000 fs'],
}

# 2d thermofield 
thermofield_2d_100 = pd.read_csv('bosons/results/Thermofield_2d_time_prop_100_beta_10.csv')
thermofield_2d_1000 = pd.read_csv('bosons/results/Thermofield_2d_time_prop_1000_beta_10.csv')
thermofield_2d_10000 = pd.read_csv('bosons/results/Thermofield_2d_time_prop_10000_beta_10.csv')

thermofield_2d_merged = thermofield_2d_100.merge(thermofield_2d_1000,on='exact energy',suffixes=(' 100 fs',' 1000 fs'))
thermofield_2d_10000 = thermofield_2d_10000.rename(columns={c: f'{c} 10000 fs' for c in thermofield_2d_10000.columns if c != 'exact energy'})
thermofield_2d_merged = thermofield_2d_merged.merge(thermofield_2d_10000,on='exact energy')
thermofield_2d_merged = thermofield_2d_merged.sort_values(by='exact energy')
## error d^i_j
thermofield_di_j_error = {
    'Exact energy':thermofield_2d_merged['exact energy'],
    '100 fs':thermofield_2d_merged['OPT Max d^i_j error 100 fs'],
    '1000 fs':thermofield_2d_merged['OPT Max d^i_j error 1000 fs'],
    '10000 fs':thermofield_2d_merged['OPT Max d^i_j error 10000 fs'],}
## error d^ij
thermofield_dij_error = {
    'Exact energy':thermofield_2d_merged['exact energy'],
    '100 fs':thermofield_2d_merged['OPT Max d^ij error 100 fs'],
    '1000 fs':thermofield_2d_merged['OPT Max d^ij error 1000 fs'],
    '10000 fs':thermofield_2d_merged['OPT Max d^ij error 10000 fs'],}
## error d_ij
thermofield_d_ij_error = {
    'Exact energy':thermofield_2d_merged['exact energy'],
    '100 fs':thermofield_2d_merged['OPT Max d_ij error 100 fs'],
    '1000 fs':thermofield_2d_merged['OPT Max d_ij error 1000 fs'],
    '10000 fs':thermofield_2d_merged['OPT Max d_ij error 10000 fs'],}
## retrieved energy error
thermofield_opt_error = {
    'Exact energy':thermofield_2d_merged['exact energy'],
    '100 fs':thermofield_2d_merged['OPT Retrieved energy error 100 fs'],
    '1000 fs':thermofield_2d_merged['OPT Retrieved energy error 1000 fs'],
    '10000 fs':thermofield_2d_merged['OPT Retrieved energy error 10000 fs'],}

thermofield_CC_opt_error = {
    'Exact energy':thermofield_2d_merged['exact energy'],
    '100 fs':thermofield_2d_merged['OPT CC_energy error 100 fs'],
    '1000 fs':thermofield_2d_merged['OPT CC_energy error 1000 fs'],
    '10000 fs':thermofield_2d_merged['OPT CC_energy error 10000 fs'],}


# 2d tnoe 
tnoe_2d_100 = pd.read_csv('bosons/results/Tnoe_2d_time_prop_100_beta_0.5.csv')
tnoe_2d_1000 = pd.read_csv('bosons/results/Tnoe_2d_time_prop_1000_beta_0.5.csv')
tnoe_2d_10000 = pd.read_csv('bosons/results/Tnoe_2d_time_prop_10000_beta_0.5.csv')

tnoe_2d_merged = tnoe_2d_100.merge(tnoe_2d_1000,on='exact energy',suffixes=(' 100 fs',' 1000 fs'))
tnoe_2d_10000 = tnoe_2d_10000.rename(columns={c: f'{c} 10000 fs' for c in tnoe_2d_10000.columns if c != 'exact energy'})
tnoe_2d_merged = tnoe_2d_merged.merge(tnoe_2d_10000,on='exact energy')
tnoe_2d_merged = tnoe_2d_merged.sort_values(by='exact energy')

## error d^i_j
tnoe_di_j_error = {
    'Exact energy':tnoe_2d_merged['exact energy'],
    '100 fs':tnoe_2d_merged['OPT Max d^i_j error 100 fs'],
    '1000 fs':tnoe_2d_merged['OPT Max d^i_j error 1000 fs'],
    '10000 fs':tnoe_2d_merged['OPT Max d^i_j error 10000 fs'],}
## error d^ij
tnoe_dij_error = {
    'Exact energy':tnoe_2d_merged['exact energy'],
    '100 fs':tnoe_2d_merged['OPT Max d^ij error 100 fs'],
    '1000 fs':tnoe_2d_merged['OPT Max d^ij error 1000 fs'],
    '10000 fs':tnoe_2d_merged['OPT Max d^ij error 10000 fs'],}
## error d_ij
tnoe_d_ij_error = {
    'Exact energy':tnoe_2d_merged['exact energy'],
    '100 fs':tnoe_2d_merged['OPT Max d_ij error 100 fs'],
    '1000 fs':tnoe_2d_merged['OPT Max d_ij error 1000 fs'],
    '10000 fs':tnoe_2d_merged['OPT Max d_ij error 10000 fs'],}
## retrieved energy error
tnoe_opt_error = {
    'Exact energy':tnoe_2d_merged['exact energy'],
    '100 fs':tnoe_2d_merged['OPT Retrieved energy error 100 fs'],
    '1000 fs':tnoe_2d_merged['OPT Retrieved energy error 1000 fs'],
    '10000 fs':tnoe_2d_merged['OPT Retrieved energy error 10000 fs'],}


# 2d DHO approximations 
tnoe_dho_2d_100 = pd.read_csv('bosons/results/Tnoe_2d_time_prop_harmonic_hamiltonian_100_beta_0.5_init_DHO_1_approx.csv')
tnoe_dho_2d_1000 = pd.read_csv('bosons/results/Tnoe_2d_time_prop_harmonic_hamiltonian_1000_beta_0.5_init_DHO_1_approx.csv')
tnoe_dho_2d_10000 = pd.read_csv('bosons/results/Tnoe_2d_time_prop_harmonic_hamiltonian_10000_beta_0.5_init_DHO_1_approx.csv')

tnoe_dho_2d_merged = tnoe_dho_2d_100.merge(tnoe_dho_2d_1000,on='exact energy',suffixes=(' 100 fs',' 1000 fs'))
tnoe_dho_2d_10000 = tnoe_dho_2d_10000.rename(columns={c: f'{c} 10000 fs' for c in tnoe_dho_2d_10000.columns if c != 'exact energy'})
tnoe_dho_2d_merged = tnoe_dho_2d_merged.merge(tnoe_dho_2d_10000,on='exact energy')
tnoe_dho_2d_merged = tnoe_dho_2d_merged.sort_values(by='exact energy')

tnoe_dho_di_j_error = {
    'Exact energy':tnoe_dho_2d_merged['exact energy'],
    '100 fs':tnoe_dho_2d_merged['OPT Max d^i_j error 100 fs'],
    '1000 fs':tnoe_dho_2d_merged['OPT Max d^i_j error 1000 fs'],
    '10000 fs':tnoe_dho_2d_merged['OPT Max d^i_j error 10000 fs'],}

tnoe_dho_opt_error = {
    'Exact energy':tnoe_dho_2d_merged['exact energy'],
    '100 fs':tnoe_dho_2d_merged['OPT Retrieved energy error 100 fs'],
    '1000 fs':tnoe_dho_2d_merged['OPT Retrieved energy error 1000 fs'],
    '10000 fs':tnoe_dho_2d_merged['OPT Retrieved energy error 10000 fs'],}

results_dict = {'tdcc_1d_ground_state':pd.DataFrame(tdcc_1d_ground_state),
'tdcc_1d_2nd_excited_state':pd.DataFrame(tdcc_1d_2nd_excited_state),
'tdcc_2d_T_1_error':pd.DataFrame(tdcc_2d_T_1_error),
'tdcc_2d_T_2_error':pd.DataFrame(tdcc_2d_T_2_error),
'tdcc_2d_CC_error':pd.DataFrame(tdcc_2d_CC_error),
'tdcc_2d_opt_error':pd.DataFrame(tdcc_2d_opt_error),
'thermofield_di_j_error':pd.DataFrame(thermofield_di_j_error),
'thermofield_dij_error':pd.DataFrame(thermofield_dij_error),
'thermofield_d_ij_error':pd.DataFrame(thermofield_d_ij_error),
'thermofield_CC_error':pd.DataFrame(thermofield_CC_opt_error),
'thermofield_opt_error':pd.DataFrame(thermofield_opt_error),
'tnoe_di_j_error':pd.DataFrame(tnoe_di_j_error),
'tnoe_dij_error':pd.DataFrame(tnoe_dij_error),
'tnoe_d_ij_error':pd.DataFrame(tnoe_d_ij_error),
'tnoe_opt_error':pd.DataFrame(tnoe_opt_error),
'tnoe_dho_di_j_error':pd.DataFrame(tnoe_dho_di_j_error),
'tnoe_dho_opt_error':pd.DataFrame(tnoe_dho_opt_error),}

with pd.ExcelWriter('./bosons/results/boson_results.ods', engine='odf') as writer:
    for name, df in results_dict.items():
        df.to_excel(writer, sheet_name=name[:31], index=False)

# breakpoint()