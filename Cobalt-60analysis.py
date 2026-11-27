#key imports
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from scipy.stats import chi2

#setting up arrays containing the results and errors
#these values correspond to the ratio of the normalised counts at angle theta relative to angle of 90 degrees
#also establishing the theoretical a and b values, noting that r0 is taken as the 90 degree reading
#degrees of freedom determined for later use in chi squared calculations (note 3 arises as 3 parameters of interest)
theta=np.array([30, 70, 112.5, 136, 157.5, 180, 205])
normcounts=np.array([0.814600034, 0.822785969, 0.755244755, 0.987293195, 0.961964864, 1.124680198, 0.900562852])
normerrors=np.array([0.019889997, 0.018322605, 0.039930296, 0.020175834, 0.043730722, 0.041519385, 0.016377922])
theta2=np.array([90, 180])
normcounts2=np.array([1, 1.124680198])
errors2=np.array([0.013059906, 0.019889997])
apred=1/8
bpred=1/24
r0pred=0.045
dof=len(normcounts)-3

#establishing the predicted angular dependence for cobalt, which will be used in the least squares method
def R(theta, r0, a, b):
    rad=np.deg2rad(theta)
    return r0*(1+(a*(np.cos(rad))**2)+(b*(np.cos(rad))**4))

#this part implements the weighted least squares method
#the curve_fit function finds the parameters that best fit to the data
#it outputs the parameters in an array and also outputs a 3x3 matrix, the diagonal elements being the covariances of each parameter
parameters=[r0pred, apred, bpred]
params, paramcovs=curve_fit(R, theta, normcounts, p0=parameters, sigma=normerrors, absolute_sigma=True)

#extracting the parameters and then calculating their errors. The standard deviation (root(variance)) taken as their errors
r0calc, acalc, bcalc=params
paramerrors=np.sqrt(np.diag(paramcovs))
dr0, da, db=paramerrors
print(f"Calculated a={acalc:.3f}±{da:.3f}")
print(f"Calculated b={bcalc:.3f}±{db:.3f}")

#chi squared can determine how well this curve fits the data
#reduced chi squared can better reflect this fitting, by accounting for the degrees of freedom
predrates=R(theta, r0calc, acalc, bcalc)
chisquared=np.sum(((normcounts-predrates)/(normerrors))**2)
redchisquared=chisquared/dof
pvalue = chi2.sf(chisquared, dof)
print(f"Chi-squared={chisquared:.3f}")
print(f"Reduced Chi-squared={redchisquared:.3f}")
print(f"P-value = {pvalue:.115f}")

#plotting the data points and fitted curve
#finding the chi squared for the fitted vs the theoretical curve
thetaext=np.linspace(min(theta), max(theta), 1000)
fittedcurve=R(thetaext, r0calc, acalc, bcalc)
theorcurve=R(thetaext, 1, apred, bpred)
theorval=R(theta, 1, apred, bpred)
chisquaredtheor=np.sum(((normcounts-theorval)/normerrors)**2)
pvalue=chi2.sf(chisquaredtheor, len(normcounts))
print(f"P-value for fitted vs data={pvalue:.3f}")
plt.errorbar(theta, normcounts, yerr=normerrors, ecolor='black', capsize=3, label='Cobalt-60 normalised count rates.', fmt='x', color='black')
plt.plot(thetaext, fittedcurve, label='Curve fitted to data.')
plt.plot(thetaext, theorcurve, label='Theoretical curve.')
plt.xlabel('Detector angle (degrees)')
plt.ylabel('Normalised count rate relative to 90° (counts s$^{-1}$)')
plt.ylim(0.2, 1.4) 
plt.legend(loc='lower right', fontsize=6)
plt.savefig('Cobalt-60 data 1.', dpi=300)
plt.show()

plt.errorbar(theta2, normcounts2, yerr=errors2, ecolor='black', capsize=3, label='Cobalt-60 normalised count rates.', fmt='x', color='black')
plt.plot(thetaext, theorcurve, label='Theoretical curve.')
plt.xlabel('Detector angle (degrees)')
plt.ylabel('Normalised count rate relative to 90° (counts s$^{-1}$)')
plt.ylim(0.7, 1.4) 
plt.legend(loc='lower right', fontsize=6)
plt.savefig('Cobalt-60 data 2.', dpi=300)
plt.show()
