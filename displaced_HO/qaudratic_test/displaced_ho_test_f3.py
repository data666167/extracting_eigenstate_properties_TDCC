import numpy as np
import displaced_ho_funcs_f3 as dof
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
hamiltonian = {}

test = 'thermo'
# test = ''
time = True

def hamiltonian_choice(order):
    if order == 0:
        hamiltonian[(0,0)] = 3
        hamiltonian[(1,0)] = np.array([1,1])*0 
        hamiltonian[(1,1)] = np.array([[4,0],
                                    [0,5]],dtype=complex)
                                    
        hamiltonian[(2,0)] = 0*np.array([[.2+0.j, .1+0.j],
                                    [.1+0.j, .3+0.j]],
                                    dtype=complex)
        ext = "2_DHO"
        
    if order == 1:
        hamiltonian[(0,0)] = -1
        hamiltonian[(1,0)] = np.array([1,5]) 
        hamiltonian[(1,1)] = np.array([[4,.1],
                                    [.1,3]],dtype=complex)
                                    
        hamiltonian[(2,0)] = 0*np.array([[.2+0.j, .1+0.j],
                                    [.1+0.j, .3+0.j]],
                                    dtype=complex)
        ext = "2_HO"
        
        
        
    if order == 2:
        hamiltonian[(0,0)] = -1
        hamiltonian[(1,0)] = np.array([1,5]) 
        hamiltonian[(1,1)] = np.array([[4,.1],
                                    [.1,3]],dtype=complex)
                                    
        hamiltonian[(2,0)] = 0*np.array([[.4+0.j, .5+0.j],
                                    [.5+0.j, .8+0.j]],
                                    dtype=complex)
        ext = "2_QUAD"
    
    if order == 3:
        hamiltonian[(0,0)] = -1
        hamiltonian[(1,0)] = np.array([1,5]) 
        hamiltonian[(1,1)] = np.array([[4,.1],
                                    [.1,3]],dtype=complex)
                                    
        hamiltonian[(2,0)] = np.array([[2+0.j, .1+0.j],
                                    [.1+0.j, 3+0.j]],
                                    dtype=complex)
        ext = "2_QUAD_strong"
    
    if order == 4:
        hamiltonian[(0,0)] = -30
        hamiltonian[(1,0)] = np.array([1,5]) 
        hamiltonian[(1,1)] = np.array([[4,.1],
                                    [.1,3]],dtype=complex)
                                    
        hamiltonian[(2,0)] = np.array([[.2+0.j, .1+0.j],
                                    [.1+0.j, .3+0.j]],
                                    dtype=complex)
        ext = "2_QUAD_strong_negative"

    
    if order == 5:
        hamiltonian[(0,0)] =  0
        hamiltonian[(1,0)] = np.array([1, 1.2, 1.6,-4,0],dtype=complex) 
        hamiltonian[(1,1)] = np.array([[ 40, -1,  1,  1,  1],
                                        [-1,  20,  1,  2,  0],
                                        [ 1,  1,  12, -1, -2],
                                        [ 1,  2, -1,  10, -2],
                                        [ 1,  0, -2, -2,  9]],dtype=complex)
        
        hamiltonian[(2,0)] = np.array([[ 7,  1,  0,  1,  1],
                                        [ 1,  5, -2,  0,  0],
                                        [ 0, -2,  7,  0, -1],
                                        [ 1,  0,  0, 10,  0],
                                        [ 1,  0, -1,  0,  9]],dtype=complex)
        
        if linear_disp := True:
            hamiltonian[(1,1)] = np.diag(np.diag(hamiltonian[(1,1)])) 
            hamiltonian[(2,0)] *= 0
            ext = "5D_DHO"

        if weak_coupling := False:
            diags = np.diag(np.diag(hamiltonian[1,1]))
            hamiltonian[(1,1)] -= diags
            hamiltonian[(1,1)] *= 0.1
            hamiltonian[(2,0)] *= 0.1
            plt.title('Partition function comparision for 5d Weak Harmonic system ')
        
        if off_diagonal_coupling := False:
            diags = np.diag(np.diag(hamiltonian[1,1]))
            hamiltonian[(1,1)] -= diags
            hamiltonian[(1,1)] *= 0.1
            hamiltonian[(1,1)] += diags
            
            diags_off_diagonal = np.diag(np.diag(hamiltonian[2,0]))
            hamiltonian[(2,0)] -= diags_off_diagonal
            hamiltonian[(2,0)] *= 0.1
            hamiltonian[(2,0)] += diags_off_diagonal
        
    if order == 6:
        hamiltonian[(0,0)] = -50
        hamiltonian[(1,0)] = np.array([8]) 
        hamiltonian[(1,1)] = np.array([[4]],dtype=complex)
                                    
        hamiltonian[(2,0)] = np.array([[0]],
                                    dtype=complex)
        ext = "test"
    
    hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
    hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
    # breakpoint()
    return(hamiltonian,ext)    

if test == 'thermo':
    hamiltonian,ext = hamiltonian_choice(0)
    exact_h = dof.exact_hamiltonian(hamiltonian,False)
    
    temps = np.linspace(.5,100,1500)

    beta,exact_dho_partition,exact_ni,exact_u,exact_d_ij= dof.get_physical_properties(exact_h,temps)
    temp_out,t_0_thermo,thermo_ni,thermo_u,thermo_d_ij,_ = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])
    breakpoint()
    real_temp_exact = beta
    real_temp_thermo = temp_out
    plt.plot(real_temp_exact,exact_dho_partition)
    plt.plot(real_temp_thermo,np.exp(t_0_thermo))
    # plt.xlim(0,100)
    # plt.ylim(0,1000)
    plt.show()
    
    thermo_Z = np.exp(t_0_thermo)
    # breakpoint()
    
    diagonal_elements_exact = [np.diag(i) for i in exact_d_ij] 
    off_diagonal_elements_exact = [i[~np.eye(i.shape[0],dtype=bool)] for i in exact_d_ij]
    
    diagonal_elements_thermo = [np.diag(i) for i in thermo_d_ij] 
    off_diagonal_elements_thermo = [i[~np.eye(i.shape[0],dtype=bool)] for i in thermo_d_ij]
    
    entropy_exact = np.log(exact_dho_partition) + exact_u*(real_temp_exact)  
    entropy_thermo = np.log(thermo_Z) + thermo_u*(real_temp_thermo)
    
    F_exact = -(1/real_temp_exact)*np.log(exact_dho_partition)
    F_thermo =  -(1/real_temp_thermo)*np.log(thermo_Z)
    # Plot as usual
    
    
    fig, axs = plt.subplots(4,figsize=(8,10),sharex=True)
    axs[0].plot(real_temp_thermo,thermo_Z, label='Thermofield CCSD', color='C0')
    axs[0].plot(real_temp_exact,exact_dho_partition, 'rx', label='ED',markevery = 50)
    axs[0].set_ylabel(r'Z', )
    axs[0].tick_params(axis='both', which='major', labelsize=12)
    # axs[0].set_ylim(-1,15)
    # axs[0].legend()
    
    axs[1].plot(real_temp_thermo,thermo_u, label='Thermofield', color='C0')
    axs[1].plot(real_temp_exact,exact_u, 'rx', label='ED',markevery = 50)
    axs[1].set_ylabel(r'U', )
    
    axs[2].plot(real_temp_thermo, F_thermo, color='C0')
    axs[2].plot(real_temp_exact, F_exact, 'rx',markevery=50)
    axs[2].set_ylabel(r'F', )
    axs[2].set_ylim(-400,50)
    axs[2].tick_params(axis='both', which='major', labelsize=12)
    
    axs[3].plot(real_temp_thermo, entropy_thermo,label="Thermofield CCSD",color='C0')
    axs[3].plot(real_temp_exact, entropy_exact, 'rx',label="ED",markevery=50)
    axs[3].set_ylabel(r'S/kb', )
    axs[3].tick_params(axis='both', which='major', labelsize=12)
    axs[3].set_xlabel(r'$\beta$')
    # axs[3].legend()
    
    axs[3].set_xlim(0,2)
    axs[3].tick_params(axis='both', which='major', labelsize=12)
    
    plt.show()
    # plt.savefig(f"displaced_HO/boson_U_Z_th.png", dpi=600,bbox_inches='tight')
    breakpoint()
             
    plt.plot(real_temp_thermo, diagonal_elements_thermo,color='C0')
    plt.plot(real_temp_exact, diagonal_elements_exact,'rx',markevery=50)
    plt.ylabel(r'$d^i_i$', )
    # plt.tick_params(axis='both', which='major', labelsize=12)
    plt.xlabel(r'$\beta$')
    plt.ylim(-.5,5)
    plt.xlim(0, 1)
    plt.show()
    
    # plt.savefig(f"displaced_HO/boson_S_F_dii_th.png", dpi=600,bbox_inches='tight')
    breakpoint()
    # for ax, label in zip(axs, ["Partition Function",
    #                        "Diagonal density matrix elements",
    #                        "Off Diagonal density matrix elements"]):
    #     ax.set_ylabel('\n'.join(textwrap.wrap(label, 15)), labelpad=10)
    
    # Add shared xlabel once for all
    # fig.supxlabel('Temperature (K)')

    # # Only one legend for all
    # fig.legend([line, cross], ['Thermofield CCSD', 'ED'], loc='upper right')
    # # plt.tight_layout(rect=[0,0,1,0.95])
    # fig.savefig(f"displaced_HO/boson_dij_Z_{ext}.svg", bbox_inches='tight')
    # plt.show()
    
    # fig, axs = plt.subplots(3, 1, sharex=True)
    # line, = axs[0].plot(real_temp_thermo,thermo_u, label='Thermofield', color='C0')
    # cross, = axs[0].plot(real_temp_exact,exact_u, 'rx', label='ED',markevery = 20)
        
    # axs[1].plot(real_temp_thermo, entropy_exact, color='C0')
    # axs[1].plot(real_temp_exact, entropy_thermo, 'rx',markevery=20)
    
    # axs[2].plot(real_temp_thermo, thermo_ni, color='C0')
    # axs[2].plot(real_temp_exact, exact_ni, 'rx',markevery=20)

    # for ax, label in zip(axs, ["Internal Energy",
    #                        "Entropy",
    #                        "Mode Occupation"]):
    #     ax.set_ylabel('\n'.join(textwrap.wrap(label, 10)), labelpad=10)
    
    # # Add shared xlabel once for all
    # fig.supxlabel('Temperature (K)')

    # # Only one legend for all
    # fig.legend([line, cross], ['Thermofield CCSD', 'ED'], loc='upper right')
    # # plt.tight_layout(rect=[0,0,1,0.95])
    
    # fig.savefig(f"displaced_HO/boson_TH_U_S_Occ_{ext}.svg", bbox_inches='tight')
    
    
    # plt.plot(1/beta,(diagonal_elements_exact),'rx',markevery=20,label='ED')
    # plt.plot(1/temp_out,(diagonal_elements_thermo),label='Thermofield CCSD',linewidth=1.5)
    # plt.xlabel('Temperature (K)')
    # plt.ylabel('Intensity')    
    # plt.legend()
    # plt.tight_layout()
    # filename ='boson_TH_CCSD_Z'
    # plt.savefig(f"displaced_HO/{filename}_{ext}_int.svg", bbox_inches='tight')
    # plt.show()
    
    # plt.plot(1/beta,(off_diagonal_elements_exact),'rx',markevery=20,label='ED')
    # plt.plot(1/temp_out,(off_diagonal_elements_thermo),label='Thermofield CCSD',linewidth=1.5)
    # plt.xlabel('Temperature (K)')
    # plt.ylabel('Intensity')    
    # plt.legend()
    # plt.tight_layout()
    # filename ='boson_TH_CCSD_Z'
    # plt.savefig(f"displaced_HO/{filename}_{ext}_int.svg", bbox_inches='tight')
    # plt.show()
    
    
    # plt.plot(1/beta,exact_u,'rx',markevery=20,label='ED')
    # plt.plot(1/temp_out,thermo_u,label='Thermofield CCSD',linewidth=1.5)
    # plt.xlabel('Temperature (K)')
    # plt.ylabel('Intensity')    
    # plt.legend()
    # plt.tight_layout()
    # filename ='boson_TH_CCSD_Z'
    # plt.savefig(f"displaced_HO/{filename}_{ext}_int.svg", bbox_inches='tight')
    # plt.show()
    
    # plt.plot(1/beta,exact_dho_partition,'rx',markevery=20,label='ED')
    # plt.plot(1/temp_out,(np.exp(t_0_thermo)),label='Thermofield CCSD',linewidth=1.5)
    # plt.xlabel('Temperature (K)')
    # plt.ylabel('Intensity')    
    # plt.legend()
    # plt.tight_layout()
    # filename ='boson_TH_CCSD_Z'
    # plt.savefig(f"displaced_HO/{filename}_{ext}.svg", bbox_inches='tight')
    # plt.show()
    
    # plt.plot(1/temp_out,thermo_ni,label='Thermofield CCSD',linewidth=1.5)
    # plt.plot(1/beta,exact_ni,'rx',markevery=20,label='ED')
    # plt.xlabel('Temperature (K)')
    # plt.ylabel('Population')    
    # plt.legend()
    # plt.tight_layout()
    # filename ='boson_TH_CCSD_Z'
    # plt.savefig(f"displaced_HO/{filename}_{ext}_occ.svg", bbox_inches='tight')
    # plt.show()
    
    # breakpoint()


 
print('PROGRAM COMPLETED') 