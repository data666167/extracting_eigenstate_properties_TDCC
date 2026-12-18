import scipy as scp 
import numpy as np 
from pyscf import gto,scf,cc

from rccsd import update_amps, energy
from types import MethodType


mol = gto.M(atom = 'H 0 1 0; H 0 0 1', basis = 'ccpvdz')
mf = scf.RHF(mol).run()
mycc = cc.CCSD(mf)
breakpoint() 
