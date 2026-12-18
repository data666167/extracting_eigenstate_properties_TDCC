import qutip as qt
import numpy as np


# we will explore using the qutip package for dealing with building HO representation 

# Define system parameters
N = 10  # basis size per mode (adjust as needed)

# Create 2-mode operators
a1 = qt.tensor(qt.destroy(N), qt.qeye(N))  # mode 1 annihilation
a2 = qt.tensor(qt.qeye(N), qt.destroy(N))  # mode 2 annihilation

modes = [a1, a2]

modes = [a1, a2]
H = 0 

# Energy 
H += self.h[(0,0)]

# Linear
for i in range(len(modes)):
    H += self.h[(1,0)][i]*modes[i].dag
    H += self.h[(0,1)][i]*modes[i] 

# Quadratic  
for i in range(len(modes)):
    for j in range(len(modes)):
        H += self.h[(2,0)][i,j]*modes[i].dag*modes[j].dag  
        H += self.h[(0,2)][i,j]*modes[i]*modes[j]
        H += self.h[(1,1)][i,j]*modes[i].dag*modes[j]

# Cubic
for i in range(len(modes)):
    for j in range(len(modes)):
        for k in range(len(modes)):
            H += self.h[(3,0)][i,j,k]*modes[i]*modes[j]*modes[k]  
            H += self.h[(0,3)][i,j,k]*modes[i]*modes[j]*modes[k]
            H += self.h[(2,1)][i,j,k]*modes[i].dag*modes[j].dag*modes[k]
            H += self.h[(1,2)][i,j,k]*modes[i].dag*modes[j]*modes[k]

# Quartic  
for i in range(len(modes)):
    for j in range(len(modes)):
        for k in range(len(modes)):
            for l in range(len(modes)):
                H += self.h[(4,0)][i,j,k,l]*modes[i].dag*modes[j].dag*modes[k].dag*modes[l].dag
                H += self.h[(0,4)][i,j,k,l]*modes[i]*modes[j]*modes[k]*modes[l]
                H += self.h[(2,2)][i,j,k,l]*modes[i].dag*modes[j].dag*modes[k]*modes[l]
                H += self.h[(1,3)][i,j,k,l]*modes[i].dag*modes[j]*modes[k]*modes[l]
                H += self.h[(3,1)][i,j,k,l]*modes[i].dag*modes[j].dag*modes[k].dag*modes[l]


# prod(operator_list)
# where 
# operator_list = [modes[i].dag, modes[j].dag]
 