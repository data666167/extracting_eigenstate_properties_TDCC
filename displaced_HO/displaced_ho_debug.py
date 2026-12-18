import numpy as np
import displaced_ho_funcs as dof
import matplotlib.pyplot as plt
import pandas as pd
hamiltonian = {}

test = 0.3
# test = ''
time = True
 
def debug_partition(hamiltonian,eigvals,temps): 
    exact_hamiltonian = dof.exact_hamiltonian(hamiltonian)
    beta,exact_dho_partition,numerical_dho_partition = dof.debug_exact_properties(exact_hamiltonian
                                                                                  ,eigvals
                                                                                  ,temps)
    return(beta,exact_dho_partition,numerical_dho_partition)

def hamiltonian_test(order,dim):
    if order == 0 and dim == 1:
        hamiltonian[(0,0)] = -2
        hamiltonian[(1,0)] = np.array([0]) 
        hamiltonian[(1,1)] = np.array([[20]],dtype=complex)
                                    
        hamiltonian[(2,0)] = np.array([[0]],
                                    dtype=complex)
        hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
        hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
        
        data = np.loadtxt("displaced_HO/model_1d_linear_system_HO200_eiginfo.txt",skiprows=1).T
        eigvals = data[0,:]
    
    if order == 1 and dim == 1:
        hamiltonian[(0,0)] = -2
        hamiltonian[(1,0)] = np.array([10]) 
        hamiltonian[(1,1)] = np.array([[20]],dtype=complex)
                                    
        hamiltonian[(2,0)] = np.array([[0]],
                                    dtype=complex)
        hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
        hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
        
        data = np.loadtxt("displaced_HO/model_1d_linear_system_HO200_eiginfo.txt",skiprows=1).T
        eigvals = data[0,:]
    
    if order == 2 and dim == 1:
        hamiltonian[(0,0)] = -2
        hamiltonian[(1,0)] = np.array([10]) 
        hamiltonian[(1,1)] = np.array([[20]],dtype=complex)
                                    
        hamiltonian[(2,0)] = np.array([[5]],
                                    dtype=complex)
        hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
        hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
        
        data = np.loadtxt("displaced_HO/model_1d_linear_system_HO200_eiginfo.txt",skiprows=1).T
        eigvals = data[0,:]
        
    if order == 0 and dim == 2:
        hamiltonian[(0,0)] = -1
        hamiltonian[(1,0)] = np.array([0,0]) 
        hamiltonian[(1,1)] = np.array([[4,0],
                                    [0,3]],dtype=complex)
                                    
        hamiltonian[(2,0)] = np.array([[0, 0],
                                    [0, 0]],
                                    dtype=complex)
        
        hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
        hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
        
        data = np.loadtxt("displaced_HO/thesis_test2_ch_1_h2_HO50_T10 ",skiprows=1).T
        eigvals = data[0,:]
                
    if order == 1 and dim == 2:
        hamiltonian[(0,0)] = -1
        hamiltonian[(1,0)] = np.array([1,5]) 
        hamiltonian[(1,1)] = np.array([[4,0],
                                    [0,3]],dtype=complex)
                                    
        hamiltonian[(2,0)] = np.array([[0, 0],
                                    [0, 0]],
                                    dtype=complex)
        
        hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
        hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
        
        data = np.loadtxt("displaced_HO/thesis_test2_ch_1_h2_HO50_T10 ",skiprows=1).T
        eigvals = data[0,:]
        
    if order == 2 and dim == 2:
        print('This test is in exact')
        hamiltonian[(0,0)] = -1
        hamiltonian[(1,0)] = np.array([1,5]) 
        hamiltonian[(1,1)] = np.array([[4,.1],
                                   [.1,3]],dtype=complex)
                                  
        hamiltonian[(2,0)] = 0*np.array([[.2+0.j, .1+0.j],
                                   [.1+0.j, .3+0.j]],
                                  dtype=complex)
    
        hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
        hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
    
        data = np.loadtxt("displaced_HO/thesis_test2_ch_1_h2_HO50_T10 ",skiprows=1).T
        eigvals = data[0,:]
        

    return(hamiltonian,eigvals)
     
def debug_thermo(hamiltonian,):  
    
    exact_hamiltonian = dof.exact_hamiltonian(hamiltonian)
    beta,exact_dho_partition,numerical_dho_partition = dof.debug_exact_properties(exact_hamiltonian
                                                                                  ,eigvals
                                                                                  ,temps)
    
    
    temps = np.linspace(10,200,400)    
    temp_out,t_0_thermo,thermo_ni = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])
    
    return([beta,e])
    
#     plt.title('Partition function thermofield comparison 1d HO system')
#     plt.plot(1/beta,exact_dho_partition,label='exact')
#     plt.plot(1/temp_out,(np.exp(t_0_thermo)),'ro',markersize=0.25,label='thermofield')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Value')    
#     # plt.xlim(10,200.1)
#     # plt.ylim(20,20.3)
#     plt.legend()
#     plt.show()
    
#     plt.title('Thermal average of Number operator comparison 1d HO system')
#     plt.plot(1/beta,exact_ni,label='exact')
#     plt.plot(1/temp_out,thermo_ni,'ro',markersize=.25,label='thermofield')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Occupation number')    
#     # plt.ylim(19.1,21.1)
#     # plt.xlim(199,201)
#     plt.legend()
#     plt.show()
    
#     plt.title('Thermal average of Number operator comparison 1d DHO system')
#     plt.plot(1/beta,exact_ni,'bo',markersize=.25,label='number occupation')
#     plt.plot(1/beta,exact_dho_partition,'ro',markersize=.25,label='partition function')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Occupation number')    
#     # plt.ylim(19.1,21.1)
#     # plt.xlim(199,201)
#     plt.legend()
#     plt.show()
    
    
#     if comp_numerical := False:

#         plt.title('Partition function comparison 1d DHO system')
#         plt.plot(1/beta,(exact_dho_partition),'ro',markersize=1.75,label='exact')
#         plt.plot(1/beta,(numerical_dho_partition),'bo',markersize=0.75,label='numerical')
#         plt.xlabel('Beta temps')
#         plt.ylabel('Value')
#         # plt.xlim(0,1)
#         # plt.ylim(0,500)
#         plt.legend()
#         plt.show()
        
#         plt.title('Number function comparison 1d DHO system')
#         plt.plot(1/beta,exact_ni,'ro',markersize=0.75,label='exact')
#         plt.plot(1/beta,numer_ni,'bo',markersize=0.75,label='numerical')
#         plt.xlabel('Beta temps')
#         plt.ylabel('Value')
#         plt.legend()
#         plt.show()
    

#         t,t_0_t,_ = dof.solver(hamiltonian,200,0.01)
#         acl = np.exp(t_0_t)

#         # typing up time 
#         eigvals = data[0,:]
#         intesities = data[1,:]

#         phases = np.outer(eigvals, t)
#         signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
#         signal = signal_components.sum(axis=0)
        

        
#         plt.title('Comparison of real component of ACL')
#         plt.plot(t,signal.real,'r',label='exact finite basis')
#         plt.plot(t,acl.real,'bo',markersize=1,label='acl numerical')
#         plt.legend()
#         plt.show()
        
#         plt.title('Comparison of imag component of ACL')
#         plt.plot(t,signal.imag,'r',label='exact finite basis')
#         plt.plot(t,acl.imag,'bo',markersize=1,label='acl numerical')
#         plt.legend()
#         plt.show()

#         plt.title('Comparison of error component of ACL')
#         plt.plot(t,(acl.imag-signal.imag),label='error imag')
#         plt.plot(t,(acl.real-signal.real),label='error real') 
#         plt.legend()
#         plt.show()

# if test == 0.1:
#     # linear harmonic oscillator no vacuum
#     hamiltonian[(0,0)] = 90
#     hamiltonian[(1,0)] = np.array([7]) 
#     hamiltonian[(1,1)] = np.array([[20]],dtype=complex)
                                  
#     hamiltonian[(2,0)] = np.array([[0]],
#                                   dtype=complex)
#     hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
#     hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
#     exact_h = dof.exact_hamiltonian(hamiltonian)
    
#     data = np.loadtxt("displaced_HO/model_1d_linear_system_HO200_eiginfo.txt",skiprows=1).T
#     eigvals = data[0,:]
    
#     temps = np.linspace(10,200,400)
    
#     beta,exact_dho_partition,numerical_dho_partition,exact_ni,numer_ni = dof.get_physical_properties(exact_h,eigvals,temps)
#     temp_out,t_0_thermo,thermo_ni = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])
    
#     plt.title('Partition function thermofield comparison 1d DHO system')
#     plt.plot(1/beta,exact_dho_partition,'bo',markersize=.25,label='exact')
#     plt.plot(1/temp_out,(np.exp(t_0_thermo)),'ro',markersize=0.25,label='thermofield')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Value')    
#     plt.legend()
#     plt.show()
    
#     plt.title('Thermal average of Number operator comparison 1d DHO system')
#     plt.plot(1/beta,exact_ni,'bo',markersize=.25,label='exact')
#     plt.plot(1/temp_out,thermo_ni,'ro',markersize=.25,label='thermofield')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Occupation number')    
#     plt.legend()
#     plt.show()
    
#     plt.title('Thermal average of Number operator comparison 1d DHO system')
#     plt.plot(1/beta,exact_ni,'bo',markersize=.25,label='number occupation')
#     plt.plot(1/beta,exact_dho_partition,'ro',markersize=.25,label='partition function')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Occupation number')    
#     plt.legend()
#     plt.show()
    
# if test == 0.2:
#     # linear harmonic oscillator no vacuum
#     hamiltonian[(0,0)] = -100
#     hamiltonian[(1,0)] = np.array([7,5]) 
#     hamiltonian[(1,1)] = np.array([[20,0],
#                                    [0,4]],dtype=complex)
                                  
#     hamiltonian[(2,0)] = np.array([[0.+0.j, 0.+0.j],
#                                    [0.+0.j, 0.+0.j]],
#                                   dtype=complex)
#     hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
#     hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
#     exact_h = dof.exact_hamiltonian(hamiltonian)
    
#     data = np.loadtxt("displaced_HO/model_1d_linear_system_HO200_eiginfo.txt",skiprows=1).T
#     eigvals = data[0,:]
    
#     temps = np.linspace(10,200,400)
    
    # beta,exact_dho_partition,numerical_dho_partition,exact_ni,numer_ni = dof.get_physical_properties(exact_h,eigvals,temps)
    # temp_out,t_0_thermo,thermo_ni = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])
    
    # plt.title('Partition function thermofield comparison 1d DHO system')
    # plt.plot(1/beta,exact_dho_partition,'rx',markevery=10,label='exact')
    # plt.plot(1/temp_out,(np.exp(t_0_thermo)),label='thermofield')
    # plt.xlabel('Beta temps')
    # plt.ylabel('Value')    
    # plt.legend()
    # plt.show()
    
    # plt.title('Thermal average of Number operator comparison 1d DHO system')
    # plt.plot(1/beta,exact_ni,'rx',markevery=10,label='exact')
    # plt.plot(1/temp_out,thermo_ni,label='thermofield')
    # plt.ylabel('Occupation number')    
    # plt.xlabel('temps (k)')
    # plt.legend()
    # plt.show()
    
    # plt.title('Thermal average of Number operator comparison 1d DHO system')
    # plt.plot(1/beta,exact_ni,'bo',markersize=.25,label='number occupation')
    # plt.plot(1/beta,exact_dho_partition,'ro',markersize=.25,label='partition function')
    # plt.ylabel('Occupation number')    
    # plt.xlabel('temps (k)')
    # plt.legend()
    # plt.show()
    
        
if test == 0.3:
    # linear harmonic oscillator no vacuum
    hamiltonian[(0,0)] = -1
    hamiltonian[(1,0)] = np.array([1,5]) 
    hamiltonian[(1,1)] = np.array([[4,0],
                                   [0,3]],dtype=complex)
                                  
    hamiltonian[(2,0)] = 0*np.array([[.2+0.j, .1+0.j],
                                   [.1+0.j, .3+0.j]],
                                  dtype=complex)
    data = np.loadtxt("displaced_HO/thesis_test2_ch_1_h2_HO50_T10 ",skiprows=1).T
    
    
    hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
    hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
    
    exact_h = dof.exact_hamiltonian(hamiltonian)
    eigvals = data[0,:]
    
    temps = np.linspace(10,200,400)
    
    beta,exact_dho_partition,numerical_dho_partition,exact_ni,numer_ni = dof.get_physical_properties(exact_h,eigvals,temps)
    temp_out,t_0_thermo,thermo_ni = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])
    
    plt.title('Comparison of partition functions for a 2d quadratic system')
    plt.plot(1/beta,exact_dho_partition,'rx',markevery=20,label='Exact partition function')
    plt.plot(1/temp_out,(np.exp(t_0_thermo)),label='Thermofield partition function')
    plt.xlabel('Temperature (K)')
    plt.ylabel('Partition function value')    
    plt.legend()
    plt.show()
    
    # breakpoint()
    
    # plt.title('Thermal average of Number operator comparison 1d DHO system')
    # plt.plot(1/beta,exact_ni,'rx',markevery=10,label='exact')
    # plt.plot(1/temp_out,thermo_ni,label='thermofield')
    # plt.ylabel('Occupation number')    
    # plt.xlabel('temps (k)')
    # plt.legend()
    # plt.show()
    
    # plt.title('Thermal average of Number operator comparison 1d DHO system')
    # plt.plot(1/beta,exact_ni,'bo',markersize=.25,label='number occupation')
    # plt.plot(1/beta,exact_dho_partition,'ro',markersize=.25,label='partition function')
    # plt.ylabel('Occupation number')    
    # plt.xlabel('temps (k)')
    # plt.legend()
    # plt.show()

# if test == 0.5:
#     # this is 2d displaced harmonic oscillator 
#     hamiltonian[(0,0)] = 0.3446135+0.j 
    
#     hamiltonian[(1,0)] = np.array([0.0707106781+0.j, 0.2121320344+0.j]) 
#     hamiltonian[(1,1)] = np.array([[0.208018+0.j, 0.      +0.j],
#                                    [0.      +0.j, 0.481209+0.j]],dtype=complex)
                                 
#     hamiltonian[(2,0)] = np.array([[0.+0.j, 0.+0.j],
#                                    [0.+0.j, 0.+0.j]],
#                                   dtype=complex)
    
#     hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
#     hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
    
#     exact_h = dof.exact_hamiltonian(hamiltonian)
    
#     data = np.loadtxt("displaced_HO/model_2d_linear_system_HO75_eiginfo.txt",skiprows=1).T
#     eigvals = data[0,:]
    
#     temps = np.linspace(1,200,500)
#     beta,exact_dho_partition,numerical_dho_partition,exact_ni,_= dof.get_physical_properties(exact_h,eigvals,temps)
    
#     plt.title('Partition function comparison 2d DHO system')
#     plt.plot(beta,exact_dho_partition,label='exact')
#     plt.plot(beta,numerical_dho_partition,'--',label='numerical')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Value')
#     plt.ylim(0,500)
#     plt.legend()
#     plt.show()
    
#     temp_out,t_0_thermo,thermo_ni = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])
    
#     plt.title('Partition function thermofield comparison 2d DHO system')
#     plt.plot(beta,exact_dho_partition,label='exact')
#     plt.plot(temp_out,np.exp(t_0_thermo),'--',label='thermofield')
#     plt.xlabel('Beta temps')    
#     plt.ylabel('Value')
#     plt.legend()
#     plt.show()
    
#     plt.title('Thermal average of Number operator comparison 2d DHO system')
#     plt.plot(beta,exact_ni,label='exact')
#     plt.plot(temp_out,thermo_ni,'--',label='thermofield')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Occupation number')    
#     plt.ylim(0,500)
#     plt.legend()
#     plt.show()
#     # breakpoint()
    
    
# if test == 0.75:
#     breakpoint()
#     print('Test 0.75')
    
#     # testing 1d quadratic system 
#     hamiltonian[(0,0)] = 0.33323 # 0.3332
#     hamiltonian[(1,0)] = np.array([-0.6448813844+0.j],dtype=complex) #np.array([-0.6449],dtype=complex) 
#     hamiltonian[(1,1)] = np.array([[0.66646]],dtype=complex) #np.array([[0.6665]],dtype=complex)
#     hamiltonian[(2,0)] = np.array([[0.24]],
#                                 dtype=complex)
#     hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
#     hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
    
#     exact_h = dof.exact_hamiltonian(hamiltonian)
#     # eigenvalues = []
#     # for n in range(20):
#     #     eigenvalues.append(n*exact_h[1,1] + exact_h[0,0])
        
#     data = np.loadtxt("displaced_HO/model_1d_quadratic_system_HO200_eiginfo.txt",skiprows=1).T
#     eigvals = data[0,:]
    
#     temps = np.linspace(1,200,500)
#     beta,exact_dho_partition,numerical_dho_partition,exact_ni= dof.get_physical_properties(exact_h,eigvals,temps)
    
#     # bogoliubov_test
#     plt.title('Partition function comparison 1d quadratic system')
#     plt.plot(beta,exact_dho_partition,label='exact')
#     plt.plot(beta,numerical_dho_partition,'--',label='numerical')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Value')
#     plt.ylim(0,100)
#     plt.legend() 
#     plt.show()
    
#     # thermofield test 
#     temp_out,t_0_thermo,thermo_ni = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1],temp_var=exact_dho_partition[-1])

#     plt.title('Partition function thermofield comparison 1d quadratic system')
#     plt.plot(beta,exact_dho_partition,label='exact')
#     plt.plot(temp_out,np.exp(t_0_thermo),'--',label='thermofield')
#     plt.xlabel('Beta temps')    
#     plt.ylabel('Value')
#     plt.xlim(0,0.02)
#     plt.legend()
#     plt.show()
    
#     plt.title('Thermal average of Number operator comparison 1d quadratic system')
#     plt.plot(beta,exact_ni,label='exact')
#     plt.plot(temp_out,thermo_ni,'--',label='thermofield')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Occupation number')    
#     plt.ylim(0,500)
#     plt.legend()
#     plt.show()
#     # breakpoint()

# if test == .9:
#     # breakpoint()
#     # 0.15, 0.25
#     print('test .9')
#     hamiltonian[(0,0)] =  0.33323
#     hamiltonian[(1,0)] = np.array([0.0707106781+0.j, 0.2121320344+0.j],dtype=complex) 
#     hamiltonian[(1,1)] = np.array([[0.19429 +0.j, 0.021756+0.j],
#          [0.021756+0.j, 0.48775 +0.j]],
#                                 dtype=complex)
#     hamiltonian[(2,0)] = np.array([[-0.013728+0.j,  0.021756+0.j],
#          [ 0.021756+0.j,  0.006541+0.j]],
#                                 dtype=complex)
#     hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
#     hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
    
    
#     # hamiltonian[(0,0)] =  -10
#     # hamiltonian[(1,0)] = np.array([0, 0],dtype=complex) 
#     # hamiltonian[(1,1)] = np.array([[0.19429 +0.j, 0],
#     #      [0, 0.48775 +0.j]],
#     #                             dtype=complex)
#     # hamiltonian[(2,0)] = np.array([[0,  0],
#     #      [ 0,  0]],
#     #                             dtype=complex)
#     # hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
#     # hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
        
#     exact_h = dof.exact_hamiltonian(hamiltonian)
        
#     data = np.loadtxt("displaced_HO/H17_a_HO40_eiginfo.txt",skiprows=1).T
#     eigvals = data[0,:]
    
#     temps = np.linspace(1,200,500)
#     beta,exact_dho_partition,numerical_dho_partition,exact_ni= dof.get_physical_properties(exact_h,eigvals,temps)
#     # breakpoint()
#     # bogoliubov_test
#     # plt.title('Partition function comparison 2d quadratic system')
#     # plt.plot(beta,exact_dho_partition,label='exact')
#     # plt.plot(beta,numerical_dho_partition,'--',label='numerical')
#     # plt.xlabel('Beta temps')
#     # plt.ylabel('Value')
#     # plt.ylim(0,500)
#     # plt.legend()
#     # plt.show()
    
#     # thermofield test 
#     temp_out,t_0_thermo,thermo_ni = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])

#     plt.title('Partition function thermofield comparison 2d quadratic system')
#     plt.plot(1/beta,exact_dho_partition,label='exact')
#     plt.plot(1/temp_out,np.exp(t_0_thermo),'--',label='thermofield')
#     plt.xlabel('Beta temps')    
#     plt.ylabel('Value')
#     # plt.xlim(0,0.02)
#     plt.legend()
#     plt.show()
    
#     plt.title('Thermal average of Number operator comparison 2d quadratic system')
#     plt.plot(1/beta,exact_ni,label='exact')
#     plt.plot(1/temp_out,thermo_ni,'--',label='thermofield')
#     plt.xlabel('Beta temps')
#     plt.ylabel('Occupation number')    
#     # plt.ylim(0,500)
#     plt.legend()
#     plt.show()
    
# if test == 'Thesis':


#     print('test thesis')
#     hamiltonian[(0, 0)] = np.array(-5+0.j)
    
#     # hamiltonian[(0, 1)] = np.array([0.0707106781+0.j, 0.2121320344+0.j],dtype=complex) # test 1 
#     hamiltonian[(0, 1)] = np.array([4.7071067812+0.j, 1.4142135624+0.j],dtype=complex) # test 2  
#     hamiltonian[(1, 1)] = np.array([[3.19+0.j, 0.02+0.j],
#             [0.02+0.j, 4.42+0.j]],dtype=complex) 
#     hamiltonian[(0, 2)] = np.array([[-0.01+0.j,  4+0.j],
#             [ 4+0.j,  0.02+0.j]],dtype=complex)

#     hamiltonian[(1,0)] = hamiltonian[(0,1)].conj().copy()  
#     hamiltonian[(2,0)] = hamiltonian[(0,2)].conj().copy()
        
#     exact_h = dof.exact_hamiltonian(hamiltonian)
#     eigvals = np.array([1])    
     
#     temps = np.linspace(10,200,500)
#     beta,exact_dho_partition,numerical_dho_partition,exact_ni,_= dof.get_physical_properties(exact_h,eigvals,temps)
    
#     # thermofield test 
#     temp_out,t_0_thermo,thermo_ni = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])

#     plt.title('Partition function thermofield comparison 2d quadratic system')
#     plt.plot(1/beta,exact_dho_partition,label='exact')
#     plt.plot(1/temp_out,np.exp(t_0_thermo),'--',label='thermofield')
#     plt.xlabel('temps')    
#     plt.ylabel('Value')
#     plt.legend()
#     plt.show()
    
#     plt.title('Thermal average of Number operator comparison 2d quadratic system')
#     plt.plot(1/beta,exact_ni,label='exact')
#     plt.plot(1/temp_out,thermo_ni,'--',label='thermofield')
#     plt.xlabel('temps')
#     plt.ylabel('Occupation number')    
#     plt.legend()
#     plt.show()

# if test == 'Thesis_thermo':
#     # breakpoint()
#     print('test thermo')
    
#     time = False
#     hamiltonian[(0,0)] =  -100
#     hamiltonian[(1,0)] = np.array([1, 2, 3, 4, 5],dtype=complex) 
#     hamiltonian[(1,1)] = np.array([[ 9, -1,  1,  1,  1],
#                                     [-1,  6,  1,  2,  0],
#                                     [ 1,  1,  6, -1, -2],
#                                     [ 1,  2, -1,  6, -2],
#                                     [ 1,  0, -2, -2,  8]],dtype=complex)
    
#     hamiltonian[(2,0)] = np.array([[ 7,  1,  0,  1,  1],
#                                     [ 1,  5, -2,  0,  0],
#                                     [ 0, -2,  7,  0, -1],
#                                     [ 1,  0,  0, 10,  0],
#                                     [ 1,  0, -1,  0,  9]],dtype=complex)
    
    
#     if linear_disp := True:
#         hamiltonian[(1,1)] = np.diag(np.diag(hamiltonian[(1,1)])) 
#         hamiltonian[(2,0)] *= 0
#         plt.title('Partition function comparision for 5d Linearly displaced harmonic oscilator system')
    
#     if weak_coupling := False:
#         diags = np.diag(np.diag(hamiltonian[1,1]))
#         hamiltonian[(1,1)] -= diags
#         hamiltonian[(1,1)] *= 0.1
#         hamiltonian[(2,0)] *= 0.1
#         plt.title('Partition function comparision for 5d Weak Harmonic system ')
    
#     if off_diagonal_coupling := False:
#         diags = np.diag(np.diag(hamiltonian[1,1]))
#         hamiltonian[(1,1)] -= diags
#         hamiltonian[(1,1)] *= 0.1
#         hamiltonian[(1,1)] += diags
        
#         diags_off_diagonal = np.diag(np.diag(hamiltonian[2,0]))
#         hamiltonian[(2,0)] -= diags_off_diagonal
#         hamiltonian[(2,0)] *= 0.1
#         hamiltonian[(2,0)] += diags_off_diagonal
        
#         plt.title('Partition function comparision for 5d weakly coupled quadratic system')
     
#     else: 
#         plt.title('Partition function comparision for 5d strongly coupled quadratic system') 
     
#     hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
#     hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
        
#     exact_h = dof.exact_hamiltonian(hamiltonian)
#     breakpoint()
#     data = np.loadtxt("displaced_HO/H17_a_HO40_eiginfo.txt",skiprows=1).T
#     eigvals = data[0,:]
    
#     temps = np.linspace(10,300,5000)
#     beta,exact_dho_partition,numerical_dho_partition,pop,_= dof.get_physical_properties(exact_h,eigvals,temps)

#     # thermofield test 
#     temp_out,t_0_thermo,s = dof.solver(hamiltonian,0,1,True,True,temps,temps[-1])

#     plt.plot(1/beta,exact_dho_partition,'rx',label='Exact partition function')
#     plt.plot(1/temp_out,np.exp(t_0_thermo),label='Thermofield derived partition function')
#     plt.xlabel('Tempreture (K)')    
#     plt.ylabel('Value of the partiton function')
#     plt.legend()
#     plt.show()

    



     

if time == True:
    
    hamiltonian[(0,0)] = -1
    hamiltonian[(1,0)] = np.array([1,5]) 
    hamiltonian[(1,1)] = np.array([[3,.5],
                                   [.5,4]],dtype=complex)
                                  
    hamiltonian[(2,0)] = 2*np.array([[1+0.j, .8+0.j],
                                   [.8+0.j, .9+0.j]],
                                  dtype=complex)
    
      
    hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
    hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()
    
    data = np.loadtxt("displaced_HO/thesis_test_ch_1_h2_HO50_T10_strong",skiprows=1).T
    t,t_0_t,_ = dof.solver(hamiltonian,200,0.01)
    acl = np.exp(t_0_t)
    eigvals = data[0,:]
    intesities = data[1,:]

    phases = np.outer(eigvals, t)
    signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
    signal = signal_components.sum(axis=0)


    plt.title('Comparison of real component of ACL')
    plt.plot(t,signal.real,label='exact')
    plt.plot(t,acl.real,'--',label='acl')
    plt.legend()
    plt.show()

    plt.title('Comparison of imaginary component of ACL')
    plt.plot(t,signal.imag,label='exact')
    plt.plot(t,acl.imag,'--',label='acl')
    plt.legend()
    plt.show()

    freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
    ft = np.fft.fftshift(np.fft.fft(acl))/len(t)
    ftexact = np.fft.fftshift(np.fft.fft(signal))/len(t)

    plt.plot(freq,np.abs(ftexact),label='exact')
    plt.plot(freq,np.abs(ft),'--',label='acl')
    plt.xlim(-10,30)
    plt.legend()
    plt.show()
 
    
print('PROGRAM COMPLETED') 