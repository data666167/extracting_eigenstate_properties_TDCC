import matplotlib.pyplot as plt

# I need to plot the error in the extracted energies using our procedure
# i get the energies from previous tabulation  

time_prop_fs = [10,100,1000,10000]
			

# -2.08947201838093
eval_error_1= [0.000800573961720286,
0.000764668414510172,
3.54373683499887E-05,
4.73195659989045E-07]		

# -3.22840993057736
eval_error_2=[0.00182902632547011,	
0.00184244126638999	,
1.35625139301432E-05,
1.44363919929447E-07]

# 0.321482873466323
eval_error_3 =[0.000996470461901988,
0.00100531482767202 ,
8.82689075704102E-06,
1.95054349894086E-08]

# 4.89052273371001
eval_error_4 =[0.000397331920970245,
0.000454813109960206,
5.70814131304331E-05,
4.05263540059764E-07]


markers = ['o', 's', 'D', '^']
labels  = [r"$E_1$", r"$E_2$", r"$E_3$", r"$E_4$"]
errors  = [eval_error_1, eval_error_2, eval_error_3, eval_error_4]

for err, m, lab in zip(errors, markers, labels):
    plt.loglog(time_prop_fs, err,
               marker=m,
               linestyle='-',
               linewidth=1.2,
               markersize=4,
               label=lab)

plt.xlabel(r"Propagation time (fs)")
plt.ylabel(r"Energy error (eV)")

plt.legend(frameon=False, loc='lower left')
plt.tight_layout()
plt.show()