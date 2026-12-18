import numpy as np
from . import thermodynamic_utils as th
import scipy as scp
import matplotlib.pyplot as plt
import textwrap

hamiltonian = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

# initialization  
n_el = 3
n_orbs = np.shape(hamiltonian)[0]
mu,n_p = th.fermi_dirac_mu(hamiltonian,reference_temp=10,number_electrons=n_el)
# n_p = np.ones(n_orbs)*(n_el/n_orbs)

H_tilde_dict = th.h_tilde(hamiltonian,n_p)
N_tilde_dict = th.n_tilde(n_p)
 
init_density = (n_el/len(n_p))*np.eye(len(n_p))
breakpoint()
T_1_init = th.initialize_tamplitude(init_density,n_p)
t_0_init = n_orbs*np.log(1+((n_el/n_orbs)/(1-(n_el/n_orbs))))
y_init = np.concatenate((np.array([t_0_init]),T_1_init.flatten()))

init_temp = 0.1 
final_temp = 1000
stepsize = 0.01

temp_range_thermo = np.linspace(init_temp,final_temp,100000)

# Thermofield
# Imaginary time range propagation 
# imag_time = 1/(temp_range_thermo) # include units
imag_time = np.flip(np.linspace(1/init_temp,0,1000))

y_sol = scp.integrate.solve_ivp(th.fermi_thermofield_prop,(0,imag_time[-1]),y_init,
                                t_eval=(imag_time),args=(H_tilde_dict,N_tilde_dict,n_p),
                                method='DOP853',rtol=1e-12,atol=1e-14)

# Post processing
t_0_values = (np.exp(np.array([y_sol.y.T[i][:1] for i in range(len(y_sol.t))])))
t_ai_values = np.array([y_sol.y.T[i][1:].reshape((H_tilde_dict['h_ai'].shape)) for i in range(len(y_sol.t))])

sin_theta = np.sqrt(n_p)
cos_theta = np.sqrt(1-n_p)

occ_thermo = []
U_thermo = []
for t_mat in t_ai_values:
    RDM = (np.einsum('p,q,pq->pq', sin_theta, sin_theta, np.eye(n_orbs)) +
                    np.einsum('p,q,pq->pq', cos_theta, sin_theta, t_mat))
    U = (np.trace(H_tilde_dict['h_ij']) +  np.einsum('ia,ai->',H_tilde_dict['h_ia'],t_mat))
    
    occ_thermo.append(np.flip(np.linalg.eigvalsh(RDM)))
    U_thermo.append(U)


chem_pot_thermo = []
for t_mat in t_ai_values:
 
    dT_N = np.zeros_like(t_mat)
    dT_N += N_tilde_dict['n_ai']
    dT_N += np.einsum('ac,ci->ai', N_tilde_dict['n_ab'], t_mat)
    dT_N -= np.einsum('ki,ak->ai', N_tilde_dict['n_ij'], t_mat)
    dT_N -= np.einsum('kc,ak,ci->ai', N_tilde_dict['n_ia'], t_mat, t_mat)

    dT_H = np.zeros_like(t_mat)
    dT_H += H_tilde_dict['h_ai']
    dT_H += np.einsum('ac,ci->ai', H_tilde_dict['h_ab'], t_mat)
    dT_H -= np.einsum('ki,ak->ai', H_tilde_dict['h_ij'], t_mat)
    dT_H -= np.einsum('kc,ak,ci->ai', H_tilde_dict['h_ia'], t_mat, t_mat)

    mu = np.einsum('p,p,pp->', cos_theta, sin_theta, dT_H) / np.einsum('p,p,pp->', cos_theta, sin_theta, dT_N)
    chem_pot_thermo.append(mu)

beta,U_anal,occ_anal,Z_anal,chem_pot_anal,dens_mats = th.analytic_results(.1,1000,hamiltonian,n_el)
mu_int = scp.integrate.cumulative_simpson(chem_pot_thermo,x=y_sol.t)
chem_pot_thermo = np.block([np.array(0),mu_int])-np.log((1-(n_el/n_orbs))/(n_el/n_orbs))

e_el = np.sum(np.linalg.eigvalsh(hamiltonian)[:n_el])
entropy_thermo = (np.log(t_0_values.flatten()) + (np.array(U_thermo))*beta - n_el*chem_pot_thermo)
entropy_anal = (np.log(Z_anal) + (np.array(U_anal))*beta - (n_el*np.array(chem_pot_anal)))
arr1 = np.stack(occ_thermo, axis=0)   # shape (N, 5)
arr2 = np.stack(occ_anal, axis=0)   # shape (N, 5)
entropy_based_partial_occ_thermo = -np.sum(arr1*np.log(arr1)+(1-arr1)*np.log(1-arr1),axis=1)
entropy_based_partial_occ_anal = -np.sum(arr2*np.log(arr2)+(1-arr2)*np.log(1-arr2),axis=1) 

helmholtz_thermo = -(1/(y_sol.t))*np.log(t_0_values.flatten())  + n_el*np.array(chem_pot_thermo/beta)
helmholtz_anal =  -(1/np.array(beta))*np.log(Z_anal) + n_el*(np.array(chem_pot_anal)/beta)
 
# Plot Z U F S thermodynamic quantities 
idx = list(range(0, len(beta),10))
if idx[-1] != len(beta) - 1:
    idx.append(len(beta) - 1)
fig, axs = plt.subplots(4,figsize =(8,10) ,sharex=True)
l1, = axs[0].plot(y_sol.t, np.log10(t_0_values.flatten()), label="Thermofield CCS") 
l2, = axs[0].plot(beta, np.log10(Z_anal), 'rx', label="Exact",markevery=5)

axs[1].plot(y_sol.t, U_thermo, label="Thermofield CCS")
axs[1].plot(beta, U_anal, 'rx', label="Exact",markevery=5)
axs[2].plot(y_sol.t, helmholtz_thermo, label="Thermofield CCS")
axs[2].plot(beta, helmholtz_anal, 'rx', label="Exact",markevery=5)
axs[2].set_ylim(-100, 0)

axs[3].plot(y_sol.t, entropy_thermo, label="Thermofield CCS")
axs[3].plot(beta, entropy_anal, 'rx', label="Exact",markevery=5)

axs[3].set_xlabel(r'$\beta$ eV$^{-1}$')
axs[3].set_xlim(0, 1)
axs[0].set_ylabel(r'$\log_{10}(Z)$')
axs[1].set_ylabel(r'$U$')
axs[2].set_ylabel(r'$F$')
axs[3].set_ylabel(r'$S/kb$')
plt.show()

# Plot of chemical potential 
plt.plot(y_sol.t,np.array(chem_pot_thermo),label='Thermofield CCS')
plt.plot(beta,np.array(chem_pot_anal),'rx',label = 'Exact',markevery=50)
plt.xlabel(r'$\beta$ eV$^{-1}$')
plt.ylabel(r'$\alpha$')
plt.xlim(0,4)
plt.show()

# Plot electron occupation 
ig, ax = plt.subplots()

arr1 = np.stack(occ_thermo, axis=0)   # shape (N, 5)
arr2 = np.stack(occ_anal, axis=0)   # shape (N, 5)

entropy_based_partial_occ_thermo = -np.sum(arr1*np.log(arr1)+(1-arr1)*np.log(1-arr1),axis=1)
entropy_based_partial_occ_anal = -np.sum(arr2*np.log(arr2)+(1-arr2)*np.log(1-arr2),axis=1) 
# First list, all 5 lines same color, one legend label
# Second list, different color, one legend label
color1 = "tab:blue"
for j in range(arr1.shape[1]):
    if j == 0:
        ax.plot(y_sol.t, arr1[:, j], color=color1, label="Thermofield CCS")
    else:
        ax.plot(y_sol.t, arr1[:, j],color=color1)

for j in range(arr2.shape[1]):
    if j == 0:
        ax.plot(beta, arr2[:, j], 'rx',markevery=50, label="Exact")
    else:
        ax.plot(beta, arr2[:, j], 'rx',markevery=50)

ax.set_xlabel(r"$\beta$ eV$^{-1}$ ")
ax.set_ylabel("Partial orbital occupation")
ax.set_xlim(0,9)
plt.show()

breakpoint()
# TNOE
tnoe_init_T, tnoe_static = th.tnoe_qauntities(hamiltonian,n_el)
tnoe_t0, tnoe_t1 = tnoe_init_T

tnoe_y_init = np.concatenate((np.array([tnoe_t0]),tnoe_t1.flatten()))

tnoe_y_sol = scp.integrate.solve_ivp(th.tnoe_prop,(0,imag_time[-1]),tnoe_y_init,
                                t_eval=(imag_time),args=(tnoe_static,),
                                method='DOP853',rtol=1e-12,atol=1e-14)

# Post processing
tnoe_t_0_values = (np.exp(np.array([tnoe_y_sol.y.T[i][:1] for i in range(len(tnoe_y_sol.t))])))
tnoe_t_ai_values = np.array([tnoe_y_sol.y.T[i][1:].reshape((hamiltonian.shape)) for i in range(len(tnoe_y_sol.t))])

H,D,f,fbar = tnoe_static
tnoe_occ = []
tnoe_Us = []

for t_mat in tnoe_t_ai_values:
    RDM_tnoe = (f*D['d1']+t_mat)
    U_tnoe = (H['h0'] + np.einsum('kc,ck->',H['h1'],t_mat))
    
    tnoe_occ.append(np.flip(np.linalg.eigvalsh(RDM_tnoe)))
    tnoe_Us.append(U_tnoe)

alphas = []
for t_mat in tnoe_t_ai_values:

    dT_H = np.zeros_like(t_mat)  
    dT_H += fbar*f*H['h1']
    dT_H += fbar*np.einsum('ac,ci->ai', H['h1'], t_mat)
    dT_H -= f*np.einsum('ak,ki->ai', t_mat, H['h1'])
    dT_H -= np.einsum('ak,kc,ci->ai',  t_mat,H['h1'],t_mat)

    dT_D1 = np.zeros_like(t_mat)
    dT_D1 += fbar*f*D['d1']
    dT_D1 += fbar*t_mat
    dT_D1 -= f*t_mat
    dT_D1 -= np.einsum('ak,kc,ci->ai',  t_mat,D['d1'],t_mat)

    alpha = np.trace(dT_H)/np.trace(dT_D1)

    alphas.append(alpha)

mu_tnoe = scp.integrate.cumulative_simpson(alphas,x=y_sol.t)
chem_pot_tnoe = np.block([np.array(0),mu_tnoe])-np.log(fbar/f)
tnoe_occs = np.stack(tnoe_occ)

# Z 
plt.plot(y_sol.t, np.log(t_0_values.flatten()), label="Thermofield CCS")
plt.plot(y_sol.t, np.log(tnoe_t_0_values.flatten()),'--',label="TNOE CCS")
plt.plot(beta, np.log(Z_anal), 'rx',markevery=10, label="Exact",)
plt.ylabel(r'$\log(Z)$')
plt.legend()
plt.show()

# U
plt.plot(y_sol.t, U_thermo, label="Thermofield CCS")
plt.plot(y_sol.t,tnoe_Us,'--',label="TNOE CCS")
plt.plot(beta, U_anal, 'rx',markevery=10, label="Exact",)
plt.ylabel(r'$U$')
plt.legend()
plt.show()

# Chemical potential 
plt.plot(y_sol.t,np.array(chem_pot_thermo),label='Thermofield CCS')
plt.plot(y_sol.t,chem_pot_tnoe,'--',label="TNOE CCS")
plt.plot(beta,np.array(chem_pot_anal),'rx',markevery=10,label = 'Exact',)
plt.xlabel(r'$\beta$ eV$^{-1}$')
plt.ylabel(r'$\alpha$')
plt.legend()
# plt.ylim(-0.5,0.4)
plt.xlim(0,4)
plt.show()

# Occupation
color1 = "tab:blue"
color2 = "tab:orange"
fig, ax = plt.subplots()
for j in range(arr1.shape[1]):
    if j == 0:
        ax.plot(y_sol.t, arr1[:, j], color=color1, label="Thermofield CCS")
    else:
        ax.plot(y_sol.t, arr1[:, j],color=color1)

for j in range(tnoe_occs.shape[1]):
    if j == 0:
        ax.plot(y_sol.t, tnoe_occs[:, j],'--',color=color2, label="tnoe ccs")
    else:
        ax.plot(y_sol.t, tnoe_occs[:, j],'--',color=color2)

for j in range(arr2.shape[1]):
    if j == 0:
        ax.plot(beta, arr2[:, j], 'rx',markevery=10,label="Exact")
    else:
        ax.plot(beta, arr2[:, j], 'rx',markevery=10)


ax.set_xlabel(r"$\beta$ eV$^{-1}$ ")
ax.set_ylabel("Partial orbital occupation")
ax.set_xlim(0,9)
ax.legend()
plt.show()



breakpoint()
