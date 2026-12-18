# Given a string which represents the sum of some product of operators 
# the algorithm should spit back the correct substring of operators and coefficents for a certain mode 
# i.e for  sum (V_ij d_i d_j) for mode 1 
# it returns: mode1: V_11 d_1 + V_12 d_1 + V_21 d_1, V_22 d_2 + V_12 d_2 + V_21 d_2 
# likewise mode 2 V_22 d_2 + V_12 d_2 + V_21 d_2

import itertools

# Store each of the term of the operator as string in a list  
# V_ij(d_id_j /2 + b_i b_j /2 + d_i b_j + \delta_ij /2) 

# expected format V_ij d_i d_ j, mode: 1
# [V_ij d_i d_j, V_ij b_i b_j /2, V_ij d_i b_j]

# reads operator coefficient 
# expands sum to include only mode relevant operators ex V_ij d_i d_j -> V_11 dd + V_12 d + V_21 d   
def str_expander(alg_str, number_of_modes):
    
    # split alg str in ham coefficent and operators
    terms = alg_str.split()
    
    # Expand Hamiltonian coefficient 
    for i in range(number_of_modes):
        for j in range(number_of_modes):
            print('V_ij'.split())
            print(i)
    return #result_strings

print('homebody empt_y korm'.split())

str_expander(2,3)



# Expand sum so correct coefficient is front of term and correct operators for sum are in term 
# V_ij  

# V_ijk 1/(2sqrt(2)) (ddd + 3ddb + 3dbb + + 3d\delta_kl + 3b\delta_kl)

# V_ijkl


# separate function will read in the correct coefficients V_11 from some coefficient tensor and substitute the floats for the string for coefficient V_ij 
# We then will build the matrix for that string attributing it to that mode    