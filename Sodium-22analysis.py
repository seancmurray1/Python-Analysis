#key imports
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit 
from scipy.stats import chi2

#setting up the gaussian formula using the standard equation
def gaussian(x, A, mu, sigma):
    return A*(np.exp((-(x-mu)**2)/(2*(sigma)**2)))
        
#making arrays containing all the data and errors
#setting up the detector distances etc for the geometric relation
theta=np.array([90, 150, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 174.5, 175, 175.5, 176, 176.5, 177, 177.5, 178, 178.5, 179, 179.5, 180, 180.5, 181, 181.5, 182, 182.5, 183, 183.5, 184, 184.5, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 198, 200, 202, 204, 205])
counts=np.array([16, 21, 34, 54, 64, 67, 89, 85, 104, 106, 99, 110, 128, 122, 134, 131, 116, 130, 128, 107, 116, 139, 128, 138, 163, 143, 135, 148, 141, 142, 166, 155, 145, 116, 139, 168, 140, 144, 164, 140, 154, 139, 137, 143, 133, 135, 129, 110, 108, 135, 116, 116, 81, 67, 63, 36, 27, 25])
counterrors=np.array([4, 4.58258, 5.83095, 7.348469, 8, 8.185353, 9.433981, 9.219544, 10.19804, 10.29563, 9.949874, 10.48809, 11.31371, 11.04536, 11.57584, 11.44552, 10.77033, 11.40175, 11.31371, 10.34408, 10.77033, 11.78983, 11.31371, 11.74734, 12.76715, 11.95826, 11.61895, 12.16553, 11.87434, 11.91638, 12.8841, 12.4499, 12.04159, 10.77033, 11.78983, 12.96148, 11.83216, 12, 12.80625, 11.83216, 12.40967, 11.78983, 11.7047, 11.95826, 11.53256, 11.61895, 11.35782, 10.48809, 10.3923, 11.61895, 10.77033, 10.77033, 9, 8.185353, 7.937254, 6, 5.19615, 5])
dof=len(counts)-3
detectorr=1
detsourcesep=15

#setting up the circle overlap formula
def A(detectorr, detsourcesep, theta):
    d=detsourcesep*np.tan(np.radians(np.abs(180-theta)))
    return (np.pi*detectorr**2/90)*np.degrees(np.arccos(d/(2*detectorr)))-((d**2)**0.5)*np.sqrt(detectorr**2-d**2/4)
Ad=A(detectorr, detsourcesep, theta)

#this curve requires scaling to match the "height" of the data, which is done here
countmax=max(counts)
Amax=A(detectorr, detsourcesep, 180)
geomcounts=(Ad*countmax)/(Amax)

#similar fitting to the Cobalt source
#note width standard deviation of 20 is an estimate based on the Excel rough plot
params, paramcovs=curve_fit(gaussian, theta, counts, p0=[max(counts), theta[np.argmax(counts)], 20], sigma=counterrors, absolute_sigma=True)

#extracting parameters and their errors
Acalc, mucalc, sigmacalc=params
paramerrors=np.sqrt(np.diag(paramcovs))
dA, dmu, dsigma=paramerrors
print(f"Amplitude={Acalc:.3f}±{dA:.3f}")
print(f"Mean={mucalc:.3f}±{dmu:.3f}")
print(f"Standard deviation={sigmacalc:.3f}±{dsigma:.3f}")

#determining chi squared and reduced chi squared for comparisons
#p-value also calculated for easier comparison
predcounts=gaussian(theta, Acalc, mucalc, sigmacalc)
chisquared=np.sum(((counts-predcounts)/(counterrors))**2)
redchisquared=chisquared/dof
pvalue=chi2.sf(chisquared, dof)
print(f"Chi-squared={chisquared:.3f}")
print(f"Reduced Chi-squared={redchisquared:.3f}")
print(f"P-value = {pvalue:.8f}")

#fitting the curve to the data
xaxis=np.linspace(min(theta), max(theta), 1000)
fittedcurve=gaussian(xaxis, Acalc, mucalc, sigmacalc)
plt.errorbar(theta, counts, yerr=counterrors, fmt='x', color='black', label='Experimental count readings', markersize=3, markeredgewidth=0.5, elinewidth=0.5, capsize=1, capthick=0.5,)
plt.plot(xaxis, fittedcurve, label='Gaussian fitted to the data.')
plt.plot(theta, geomcounts, label='Theoretical counts (using (x)).')
plt.xlabel('Detector angle (degrees)')
plt.ylabel('Number of counts in 5 minutes')
plt.legend()
plt.savefig('Sodium-22 Gaussian fit.', dpi=300)
plt.show()