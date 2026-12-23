import pandas as pd

thermofield_100 = pd.read_csv('boltzman/results/Thermofield_time_prop_100.csv')
thermofield_1000 = pd.read_csv('boltzman/results/Thermofield_time_prop_1000.csv')
thermofield_10000 = pd.read_csv('boltzman/results/Thermofield_time_prop_10000.csv')

thermofield_merged = thermofield_100.merge(thermofield_1000,on='exact energy',suffixes=(' 100 fs',' 1000 fs'))
thermofield_10000 = thermofield_10000.rename(columns={c: f'{c} 10000 fs' for c in thermofield_10000.columns if c != 'exact energy'})
thermofield_merged = thermofield_merged.merge(thermofield_10000,on='exact energy')
thermofield_merged = thermofield_merged.sort_values(by='exact energy')

thermofield_density = {'exact energy':thermofield_merged['exact energy'],
                       '100 fs':thermofield_merged['OPT Max density errors 100 fs'],
                       '1000 fs':thermofield_merged['OPT Max density errors 1000 fs'],
                       '10000 fs':thermofield_merged['OPT Max density errors 10000 fs'],}

thermofield_CC_err = {'exact energy':thermofield_merged['exact energy'],
                       '100 fs':thermofield_merged['OPT CC_energy error 100 fs'],
                       '1000 fs':thermofield_merged['OPT CC_energy error 1000 fs'],
                       '10000 fs':thermofield_merged['OPT CC_energy error 10000 fs'],}

thermofield_opt = {'exact energy':thermofield_merged['exact energy'],
                   '100 fs':thermofield_merged['OPT Retrieved energy error 100 fs'],
                   '1000 fs':thermofield_merged['OPT Retrieved energy error 1000 fs'],
                   '10000 fs':thermofield_merged['OPT Retrieved energy error 10000 fs'],} 

tnoe_100 = pd.read_csv('boltzman/results/tnoe_time_prop_100.csv')
tnoe_1000 = pd.read_csv('boltzman/results/tnoe_time_prop_1000.csv')
tnoe_10000 = pd.read_csv('boltzman/results/tnoe_time_prop_10000.csv')

tnoe_merged = tnoe_100.merge(tnoe_1000,on='exact energy',suffixes=(' 100 fs',' 1000 fs'))
tnoe_10000 = tnoe_10000.rename(columns={c: f'{c} 10000 fs' for c in tnoe_10000.columns if c != 'exact energy'})
tnoe_merged = tnoe_merged.merge(tnoe_10000,on='exact energy')
tnoe_merged = tnoe_merged.sort_values(by='exact energy')

tnoe_density = {'exact energy':tnoe_merged['exact energy'],
                '100 fs':tnoe_merged['OPT Max density errors 100 fs'],
                '1000 fs':tnoe_merged['OPT Max density errors 1000 fs'],
                '10000 fs':tnoe_merged['OPT Max density errors 10000 fs'],} 
tnoe_opt = {'exact energy':tnoe_merged['exact energy'],
            '100 fs':tnoe_merged['OPT Retrieved energy error 100 fs'],
            '1000 fs':tnoe_merged['OPT Retrieved energy error 1000 fs'],
            '10000 fs':tnoe_merged['OPT Retrieved energy error 10000 fs'],} 
 

results_dict = {'thermofield_density':pd.DataFrame(thermofield_density),
                'thermofield_CC_eror':pd.DataFrame(thermofield_CC_err),
               'thermofield_opt':pd.DataFrame(thermofield_opt),
               'tnoe_density':pd.DataFrame(tnoe_density),
               'tnoe_opt':pd.DataFrame(tnoe_opt)}

with pd.ExcelWriter('./boltzman/results/boltzman_results.ods', engine='odf') as writer:
    for name, df in results_dict.items():
        df.to_excel(writer, sheet_name=name[:31], index=False)
# breakpoint()