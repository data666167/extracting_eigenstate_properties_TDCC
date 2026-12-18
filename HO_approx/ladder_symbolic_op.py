import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def ho_operator(index,coefficent,conj=False):
    # reads index
    
    # HO raising operator  
    if conj==True:
        index += 1
        coefficent *= (index)**0.5
        
        # Our values must be real
        # If a given substring makes the index of the vector less then zero
        # then its coefficients are first the prod of the square root of the index and input coefficient 
        # then it is multiplied by zero this makes it a complex zero     
        if 0 > index:
            coefficent = coefficent.real
         
        return(index,coefficent) 
    
    # HO lowering operator 
    coefficent *= (index)**(0.5)
    index -= 1 
    
    # catches when index is zero
    # can only happen when lowering 
    # the rest of the substring is processed, since the returned coefficient is the previous coefficient prod the updated
    # then the coeff is always zero for an index which was below 0 for a given substring of operators 
    # even if in matrix element the indexes match, the coefficient multiplied by the kronecker is zero thus these terms never contribute 
    if 0 > index:
        coefficent *= 0
        coefficent = coefficent.real
    return(index,coefficent)



def expression_parser_old(expr):
    # Current constraints numbers can only be in front and pre calculated 
    # String must be in the form of a single coefficient with a single operator sign
    # will fail to be correct for when numbers are multiplied ex. speak 
    
    # List to store parsed substrings and their coefficients
    operator_subexpr = []
    
    # Regular expression to match terms with optional coefficients (including floats)
    pattern = r'([+-]?\d*\.?\d*)([a-zA-Z]+)'
    
    # Add a '+' at the start if the expression doesn't begin with an operator
    if expr[0] not in '+-':
        expr = '+' + expr
    
    # Find all matches using regex
    matches = re.findall(pattern, expr)
    
    for coeff, substring in matches:
        # Default coefficient is 1 for positive terms and -1 for negative terms
        if coeff in ('', '+'):
            coeff = 1
        elif coeff == '-':
            coeff = -1
        else:
            # Convert to float if there's a decimal point, otherwise to int
            coeff = float(coeff) if '.' in coeff else int(coeff)
        
        # Append the substring and its coefficient as a tuple
        operator_subexpr.append((substring, coeff))
    
    return operator_subexpr

def expression_parser(expr):
    # List to store parsed substrings and their coefficients
    operator_subexpr = []

    # Regular expression to match terms with optional coefficients (including floats)
    pattern = r'([+-]?\d*\.?\d*)([a-zA-Z]+|$)'

    # Add a '+' at the start if the expression doesn't begin with an operator
    if expr[0] not in '+-':
        expr = '+' + expr

    # Find all matches using regex
    matches = re.findall(pattern, expr)

    for coeff, substring in matches:
        # Skip cases where both coefficient and substring are empty
        if coeff == '' and substring == '':
            continue

        # Default coefficient is 1 for positive terms and -1 for negative terms
        if coeff in ('', '+'):
            coeff = 1
        elif coeff == '-':
            coeff = -1
        else:
            # Convert to float if there's a decimal point, otherwise to int
            coeff = float(coeff) if '.' in coeff else int(coeff)

        # If substring is empty, it means it's a constant term
        if substring == '':
            substring = 'n'

        # Append the substring and its coefficient as a tuple
        operator_subexpr.append((substring, coeff))

    return operator_subexpr


def sub_expression_calculator(substring,global_coeff,matrix_index,matrix_coeff):
    # calculates the index and coefficents  
    # maybe its easier to  have the function act then build the nested function
    
    for op in reversed(substring):
    # reverese the string so it reads operations on state right to left     
        if op == 'b':
           matrix_index, matrix_coeff = ho_operator(matrix_index,matrix_coeff)
        elif op == 'd':
           matrix_index, matrix_coeff = ho_operator(matrix_index,matrix_coeff,conj=True)
        elif op == 'n':
            matrix_coeff = 1 
        else:
            raise Exception("undefined string:",op,'take an L')
        
        
    return(matrix_index,global_coeff*matrix_coeff)

def expression_builder(expr,matrix_index,matrix_coeff):
    # first parse exprs into each product with coefficient 
    sub_exprs = expression_parser(expr)
    
    # calculate and store each result from each sub expression 
    calc_sub_exprs = []
    for sub_expr in sub_exprs:
        calc_sub_exprs.append(sub_expression_calculator(sub_expr[0],sub_expr[1],matrix_index,matrix_coeff)) 
    return(calc_sub_exprs)

def matrix_element_calculator(index_0,coefficient_0,index_1,coefficient_1,expr):
    # Processes operator actions of expression on index_1
    # expr = 'db+3b'
    results = expression_builder(expr,index_1,coefficient_1)
    # Assume operator action is a list of the sums eg. i + j [(index_i,coeff_i),[index_j,coeff_j]      
    # Checks if any of the indexes from the result of operator expression 
    
    # initialize matrix element 
    matrix_element = 0
    # inner product between transformed kets and bras
    for result in results:
        if index_0 != result[0]:
            matrix_element += 0
        else: 
            matrix_element += coefficient_0*result[1] 
    return(matrix_element)


def matrix_maker(mat,expr):
    # creates the coeffs in set HO basis functions
    dim = mat.shape[0]
    for index_0 in range(dim):
        for index_1 in range(dim):
            # Each coefficient for each basis vector is one since they are all orthonormalized
            # proof:https://en.wikipedia.org/wiki/Quantum_harmonic_oscillator#Ladder_operator_method 
            coeff_0 = 1 #(1/np.sqrt(np.math.factorial(index_0)))*(np.sqrt(np.math.factorial(index_0))) 
            coeff_1 = 1 #(1/np.sqrt(np.math.factorial(index_1)))*(np.sqrt(np.math.factorial(index_1)))  
            mat[index_0,index_1] = matrix_element_calculator(index_0,coeff_0,index_1,coeff_1,expr)             
    return(mat)