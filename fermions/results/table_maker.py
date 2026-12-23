import pandas as pd

regular_100 = pd.read_csv('fermions/results/Regular_time_prop_3_100.csv')
regular_1000 = pd.read_csv('fermions/results/Regular_time_prop_3_1000.csv')
regular_10000 = pd.read_csv('fermions/results/Regular_time_prop_3_10000.csv')

# sort columns 
regular_100 = regular_100.sort_values(by='exact energy')
regular_1000 = regular_1000.sort_values(by='exact energy')
regular_10000 = regular_10000.sort_values(by='exact energy')

## opt energies
regular_opt = {'exact energy':regular_100['exact energy'],
               '100 fs':regular_100['OPT Retrieved energy error'],
               '1000 fs':regular_1000['OPT Retrieved energy error'],
               '10000 fs':regular_10000['OPT Retrieved energy error']
                   }
## LR
LR_dense_regular_opt = {'exact energy':regular_100['exact energy'],
               '100 fs':regular_100['OPT Max Linear solved L_ia density error'],
               '1000 fs':regular_1000['OPT Max Linear solved L_ia density error'],
               '10000 fs':regular_10000['OPT Max Linear solved L_ia density error']
                   } 
## thouless
thouless_dense_regular_opt = {'exact energy':regular_100['exact energy'],
               '100 fs':regular_100['OPT Max Thouless T_ai density error'],
               '1000 fs':regular_1000['OPT Max Thouless T_ai density error'],
               '10000 fs':regular_10000['OPT Max Thouless T_ai density error']
                   }
## CC energy
CC_energy_regular_opt = {'exact energy':regular_100['exact energy'],
               '100 fs':regular_100['OPT CC_energy error'],
               '1000 fs':regular_1000['OPT CC_energy error'],
               '10000 fs':regular_10000['OPT CC_energy error']
                   }


tnoe_non_uniform_100 = pd.read_csv('fermions/results/Tnoe_time_prop_3_100_beta_0.1.csv')
tnoe_non_uniform_1000 = pd.read_csv('fermions/results/Tnoe_time_prop_3_1000_beta_0.1.csv') 
tnoe_non_uniform_10000 = pd.read_csv('fermions/results/Tnoe_time_prop_3_10000_beta_0.1.csv')

# find common energies 
tnoe_merged = tnoe_non_uniform_100.merge(tnoe_non_uniform_1000, on='exact energy',suffixes=(' 100 fs',' 1000 fs'))
tnoe_non_uniform_10000 = tnoe_non_uniform_10000.rename(columns={c: f'{c} 10000 fs' for c in tnoe_non_uniform_10000.columns if c != 'exact energy'})
tnoe_merged = tnoe_merged.merge(tnoe_non_uniform_10000, on='exact energy')
tnoe_merged = tnoe_merged.sort_values(by='exact energy')

## opt energies
## extracted opt density matrix error
tnoe_opt = {'exact energy':tnoe_merged['exact energy'],
            'n_el':tnoe_merged['number of electrons 100 fs'],
            '100 fs': tnoe_merged['OPT Retrieved energy error 100 fs'],
            '1000 fs': tnoe_merged['OPT Retrieved energy error 1000 fs'],
            '10000 fs': tnoe_merged['OPT Retrieved energy error 10000 fs']
            }

tnoe_dense_opt = {'exact energy':tnoe_merged['exact energy'],
                  'n_el':tnoe_merged['number of electrons 100 fs'],
                  '100 fs': tnoe_merged['OPT Max Tnoe T_ai density error 100 fs'],
                  '1000 fs': tnoe_merged['OPT Max Tnoe T_ai density error 1000 fs'],
                  '10000 fs': tnoe_merged['OPT Max Tnoe T_ai density error 10000 fs']
                  }

## opt energies
## extracted opt density matrix error
thermofield_non_uniform_100 = pd.read_csv('fermions/results/Thermofield_time_prop_3_100_beta_0.1.csv')
thermofield_non_uniform_1000 = pd.read_csv('fermions/results/Thermofield_time_prop_3_1000_beta_0.1.csv')
thermofield_non_uniform_10000 = pd.read_csv('fermions/results/Thermofield_time_prop_3_10000_beta_0.1.csv')


# find common energies 
thermofield_merged = thermofield_non_uniform_100.merge(thermofield_non_uniform_1000, on='exact energy',suffixes=(' 100 fs',' 1000 fs'))
thermofield_non_uniform_10000 = thermofield_non_uniform_10000.rename(columns={c: f'{c} 10000 fs' for c in thermofield_non_uniform_10000.columns if c != 'exact energy'})
thermofield_merged = thermofield_merged.merge(thermofield_non_uniform_10000, on='exact energy')
thermofield_merged = thermofield_merged.sort_values(by='exact energy')

## opt energies
## extracted opt density matrix error
thermofield_opt = {'exact energy':thermofield_merged['exact energy'],
                   'n_el':thermofield_merged['number of electrons 100 fs'],                  
                   '100 fs': thermofield_merged['OPT Retrieved energy error 100 fs'],
                   '1000 fs': thermofield_merged['OPT Retrieved energy error 1000 fs'],
                   '10000 fs': thermofield_merged['OPT Retrieved energy error 10000 fs']
                    }

thermofield_CC_opt = {'exact energy':thermofield_merged['exact energy'],
                   'n_el':thermofield_merged['number of electrons 100 fs'],                  
                   '100 fs': thermofield_merged['OPT CC_energy error 100 fs'],
                   '1000 fs': thermofield_merged['OPT CC_energy error 1000 fs'],
                   '10000 fs': thermofield_merged['OPT CC_energy error 10000 fs']
                    }

thermofield_dense_opt = {'exact energy':thermofield_merged['exact energy'],
                         'n_el':thermofield_merged['number of electrons 100 fs'],
                         '100 fs': thermofield_merged['OPT Max Thermofield T_ai density errors 100 fs'],
                         '1000 fs': thermofield_merged['OPT Max Thermofield T_ai density errors 1000 fs'],
                         '10000 fs': thermofield_merged['OPT Max Thermofield T_ai density errors 10000 fs']
                        }


results_dict = {
    'TDCC energy opt':pd.DataFrame(regular_opt),
    'LR dense opt':pd.DataFrame(LR_dense_regular_opt),
    'Thouless dense opt':pd.DataFrame(thouless_dense_regular_opt),
    'CC energy opt':pd.DataFrame(CC_energy_regular_opt),
    'Tnoe energy opt':pd.DataFrame(tnoe_opt),
    'Tnoe dense opt':pd.DataFrame(tnoe_dense_opt),
    'Thermofield opt':pd.DataFrame(thermofield_opt),
    'Thermofield CC energy opt':pd.DataFrame(thermofield_CC_opt),
    'Thermofield dense opt':pd.DataFrame(thermofield_dense_opt),
}

with pd.ExcelWriter('./fermions/results/fermion_results.ods', engine='odf') as writer:
    for name, df in results_dict.items():
        df.to_excel(writer, sheet_name=name[:31], index=False)

# breakpoint()