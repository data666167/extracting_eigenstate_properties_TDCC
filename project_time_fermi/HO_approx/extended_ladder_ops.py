import numpy as np
from itertools import product
import re

class MultimodeOperator:
    def __init__(self, num_modes, basis_size_per_mode):
        self.num_modes = num_modes
        self.basis_size = basis_size_per_mode
        self.total_dim = basis_size_per_mode ** num_modes
        
        # Generate all multi-indices (n1, n2, ..., nM)
        self.basis_states = list(product(range(basis_size_per_mode), repeat=num_modes))
        self.index_map = {state: i for i, state in enumerate(self.basis_states)}
    
    def multi_index_to_flat(self, multi_index):
        """Convert (n1, n2, ...) to single matrix index"""
        return self.index_map[tuple(multi_index)]
    
    def flat_to_multi_index(self, flat_index):
        """Convert single index back to (n1, n2, ...)"""
        return self.basis_states[flat_index]
    
    def multimode_ho_operator(self, mode_index, multi_index, coeff, conj=False):
        """
        Apply ladder operator to specific mode in multimode system
        
        Args:
            mode_index: Which mode (0, 1, 2, ...) to operate on
            multi_index: Current basis state (n1, n2, ..., nM)
            coeff: Coefficient for this term
            conj: True for raising (d), False for lowering (b)
        """
        n_list = list(multi_index)
        n_mode = n_list[mode_index]
        
        if conj:  # Raising operator d_i
            if n_mode >= self.basis_size - 1:
                return []  # Can't raise beyond basis
            n_list[mode_index] += 1
            new_coeff = coeff * np.sqrt(n_mode + 1)
        else:  # Lowering operator b_i
            if n_mode == 0:
                return []  # Can't lower vacuum
            n_list[mode_index] -= 1
            new_coeff = coeff * np.sqrt(n_mode)
        
        new_multi_index = tuple(n_list)
        return [(new_multi_index, new_coeff)]

    def parse_multimode_expression(expr):
        """
        Parse expressions like 'd_0 b_1 b_1' or '2.5 d_2 b_0'
        Returns list of (coefficient, operator_sequence) tuples
        """
        # Split by + and - while keeping operators
        terms = []
        current_term = ""
        
        for char in expr.replace(" ", ""):
            if char in "+-" and current_term:
                terms.append(current_term)
                current_term = char
            else:
                current_term += char
        if current_term:
            terms.append(current_term)
        
        parsed_terms = []
        for term in terms:
            # Extract coefficient
            coeff_match = re.match(r'^([+-]?\d*\.?\d*)', term)
            coeff = float(coeff_match.group(1)) if coeff_match.group(1) else 1.0
            
            # Extract operators with mode indices
            operators = []
            op_pattern = r'([bd])_(\d+)'
            for match in re.finditer(op_pattern, term):
                op_type = match.group(1)  # 'b' or 'd'
                mode_idx = int(match.group(2))
                operators.append((op_type, mode_idx))
            
            parsed_terms.append((coeff, operators))
        
        return parsed_terms

    def build_multimode_matrix(self, expression):
        """Build matrix for multimode expression"""
        matrix = np.zeros((self.total_dim, self.total_dim), dtype=complex)
        parsed_terms = self.parse_multimode_expression(expression)
        
        for coeff, operators in parsed_terms:
            # Apply each term to all basis states
            for i, initial_state in enumerate(self.basis_states):
                # Apply sequence of operators
                current_states = [(initial_state, coeff)]
                
                for op_type, mode_idx in operators:
                    new_states = []
                    for state, amplitude in current_states:
                        results = self.multimode_ho_operator(
                            mode_idx, state, amplitude, conj=(op_type == 'd')
                        )
                        new_states.extend(results)
                    current_states = new_states
                
                # Add contributions to matrix
                for final_state, amplitude in current_states:
                    j = self.multi_index_to_flat(final_state)
                    matrix[j, i] += amplitude
        
        return matrix
        
    def parse_sum_expression(self,expr):
        """
        Parse expressions with sum notation like:
        'Sum_{ijk} V_ijk d_i b_j b_k'
        'Sum_{i<j} W_ij d_i d_j'
        'Sum_{i} h_i d_i b_i'
        """
        # Match sum pattern
        sum_pattern = r'Sum_\{([^}]+)\}\s*([A-Za-z_]\w*)\s*(.*)'
        match = re.match(sum_pattern, expr.strip())
        
        if not match:
            return None  # Not a sum expression
        
        indices_str = match.group(1)  # e.g., "ijk" or "i<j"
        coeff_name = match.group(2)   # e.g., "V_ijk"
        operators_str = match.group(3)  # e.g., "d_i b_j b_k"
        
        # Parse index constraints
        index_info = self.parse_index_constraints(indices_str)
        
        # Parse operator template
        operator_template = self.parse_operator_template(operators_str)
        
        return {
            'type': 'sum',
            'indices': index_info,
            'coefficient': coeff_name,
            'operators': operator_template
        }

    def parse_index_constraints(self,indices_str):
        """Parse index constraints like 'ijk', 'i<j', 'i!=j'"""
        # Simple case: just list of indices
        if re.match(r'^[a-z]+$', indices_str):
            return {
                'variables': list(indices_str),
                'constraints': []
            }
        
        # Handle constraints like i<j, i!=j
        constraints = []
        variables = set()
        
        # Split by commas and parse each constraint
        parts = [p.strip() for p in indices_str.split(',')]
        for part in parts:
            if '<' in part:
                left, right = part.split('<')
                variables.update([left.strip(), right.strip()])
                constraints.append(('less_than', left.strip(), right.strip()))
            elif '!=' in part:
                left, right = part.split('!=')
                variables.update([left.strip(), right.strip()])
                constraints.append(('not_equal', left.strip(), right.strip()))
            else:
                variables.add(part)
        
        return {
            'variables': list(variables),
            'constraints': constraints
        }

    def parse_operator_template(self,operators_str):
        """Parse operator template like 'd_i b_j b_k'"""
        operators = []
        op_pattern = r'([bd])_([a-z])'
        
        for match in re.finditer(op_pattern, operators_str):
            op_type = match.group(1)
            index_var = match.group(2)
            operators.append((op_type, index_var))
        
        return operators

    def expand_sum_expression(self,sum_expr, num_modes, coupling_coeffs):
        """
        Expand sum expression into individual terms
        
        Args:
            sum_expr: Parsed sum expression dict
            num_modes: Number of modes in system
            coupling_coeffs: Coefficient lookup object
        
        Returns:
            List of (coefficient_value, operator_sequence) tuples
        """
        indices = sum_expr['indices']
        variables = indices['variables']
        constraints = indices['constraints']
        
        # Generate all valid index combinations
        valid_combinations = self.generate_index_combinations(
            variables, num_modes, constraints
        )
        
        expanded_terms = []
        
        for combination in valid_combinations:
            # Map variables to actual indices
            index_map = dict(zip(variables, combination))
            
            # Get coefficient value
            coeff_indices = tuple(combination)
            coeff_value = coupling_coeffs.get_coefficient(
                sum_expr['coefficient'], coeff_indices
            )
            
            if coeff_value == 0:
                continue  # Skip zero coefficients
            
            # Generate operator sequence
            operator_sequence = []
            for op_type, index_var in sum_expr['operators']:
                mode_index = index_map[index_var]
                operator_sequence.append((op_type, mode_index))
            
            expanded_terms.append((coeff_value, operator_sequence))
    
        return expanded_terms

    def generate_index_combinations(self,variables, num_modes, constraints):
        """Generate all valid combinations of indices satisfying constraints"""
        # Start with all possible combinations
        all_combinations = list(product(range(num_modes), repeat=len(variables)))
        
        # Filter by constraints
        valid_combinations = []
        for combo in all_combinations:
            if self.satisfies_constraints(combo, variables, constraints):
                valid_combinations.append(combo)
        
        return valid_combinations

    def satisfies_constraints(self,combo, variables, constraints):
        """Check if index combination satisfies all constraints"""
        var_to_index = dict(zip(variables, combo))
        
        for constraint_type, var1, var2 in constraints:
            idx1, idx2 = var_to_index[var1], var_to_index[var2]
            
            if constraint_type == 'less_than' and idx1 >= idx2:
                return False
            elif constraint_type == 'not_equal' and idx1 == idx2:
                return False
        
        return True

    def build_matrix_with_sums(self, expression, coupling_coeffs):
        """Build matrix handling both regular and sum expressions"""
        # Check if it's a sum expression
        sum_expr = self.parse_sum_expression(expression)
        
        if sum_expr:
            # Expand sum into individual terms
            expanded_terms = self.expand_sum_expression(
                sum_expr, self.num_modes, coupling_coeffs
            )
            
            # Build matrix from expanded terms
            matrix = np.zeros((self.total_dim, self.total_dim), dtype=complex)
            
            for coeff_value, operator_sequence in expanded_terms:
                term_matrix = self.build_term_matrix(coeff_value, operator_sequence)
                matrix += term_matrix
            
            return matrix
        else:
            # Handle regular expression
            return self.build_multimode_matrix(expression)

class CouplingCoefficients:
    def __init__(self):
        self.coefficients = {}
    
    def set_coefficient(self, name, indices, value):
        """Set coefficient value for given indices"""
        if name not in self.coefficients:
            self.coefficients[name] = {}
        self.coefficients[name][tuple(indices)] = value
    
    def get_coefficient(self, name, indices):
        """Get coefficient value, return 0 if not found"""
        return self.coefficients.get(name, {}).get(tuple(indices), 0.0)
    
    def set_tensor(self, name, tensor_array):
        """Set entire coefficient tensor at once"""
        self.coefficients[name] = {}
        shape = tensor_array.shape
        
        for idx in product(*[range(s) for s in shape]):
            if tensor_array[idx] != 0:
                self.coefficients[name][idx] = tensor_array[idx]

# Setup 2-mode system
system = MultimodeOperator(num_modes=2, basis_size_per_mode=4)

# Define coupling coefficients
couplings = CouplingCoefficients()
couplings.set_coefficient('V_ijk', [0, 1, 1], 0.1)
couplings.set_coefficient('V_ijk', [1, 0, 0], 0.2)
couplings.set_coefficient('h_i', [0], 1.0)
couplings.set_coefficient('h_i', [1], 1.5)

# Build matrices for different sum expressions
expr1 = "Sum_{ijk} V_ijk d_i b_j b_k"  # Cubic coupling
expr2 = "Sum_{i} h_i d_i b_i"          # Linear coupling
expr3 = "Sum_{i<j} W_ij d_i d_j"       # Constrained sum

matrix1 = system.build_matrix_with_sums(expr1, couplings)
matrix2 = system.build_matrix_with_sums(expr2, couplings)
