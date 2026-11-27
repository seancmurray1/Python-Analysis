
#this code was provided by https://scipython.com/blog/the-kleinnishina-formula/
#the data analysis is integrated into the curve plotting to compare results
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import e, h, hbar, alpha, c, m_e

#setting up caesium data arrays
thetaexp=np.array([30, 40, 50, 60, 70, 80, 90, 100])
relcounts=np.array([1, 0.553237, 0.36201, 0.212947, 0.149063, 0.106474, 0.084753, 0.042164])
error=np.array([0.02918542, 0.01913046, 0.01449111, 0.01048837, 0.00854098, 0.00708341, 0.0062574, 0.00432601])
thetaexprad = np.radians(thetaexp)

#this next part introduces a function to scale klein-nishina formula to expected count number using the data
def scalefactor(count, sigma, error):
    A=np.sum(count*sigma/error**2)/np.sum(sigma**2/error**2)
    return A

DPI = 100

# A bunch of constants factored into a single variable.
f = (hbar * alpha / m_e / c)**2 / 2
# A grid of scattering angles in rad.
theta = np.arange(0, 2*np.pi, 0.01)
n = len(theta)


def kn(E, theta):
    nu = E * 1.e6 * e / h
    lam = c / nu

    lamp = lam + h / m_e / c * (1 - np.cos(theta))
    P = lam / lamp

    dsigma_dOmega = f * P**2 * (P + 1/P - np.sin(theta)**2)

    return dsigma_dOmega
    
def plot_diff_xsec(E):
    dsigma_dOmega=kn(E, theta)

    # Plot the polar and Cartesian plots.
    ax1.plot(theta, dsigma_dOmega, label=str(E) + r' MeV')
    
    sigma30=kn(E, np.radians(30))
    A=1/sigma30
    #scaling the values
    dsigma_plot=A*dsigma_dOmega
    # Because of the symmetry, we only really need angles 0 -> 180 deg.
    ax2.plot(np.degrees(theta[:n//2]), dsigma_plot[:n//2],
             label=str(E) + r' MeV')

# A Matplotlib figure with a polar Axes above a Cartesian one.
fig = plt.figure(figsize=(800/DPI, 1000/DPI))
ax1 = fig.add_subplot(211, projection='polar')
ax2 = fig.add_subplot(212)

# Our grid of photon energies (in MeV).
Egrid = 0.5, 0.661, 1, 2
for E in Egrid: 
    plot_diff_xsec(E)
ax2.errorbar(thetaexp, relcounts, yerr=error, fmt='x', color='black',label='Experimental count readings', markersize=3, markeredgewidth=0.5, elinewidth=0.5, capsize=1, capthick=0.5)
ax2.set_xlabel('Detector angle (degrees)')  
ax2.set_ylabel('Counts relative to 30° count reading')
# Set the Cartesian x-axis ticks to sensible values (in degrees).
ax2.set_xticks([0, 30, 45, 60, 75, 90, 100, 120, 135, 150, 180])
ax2.set_xlim(0, 180)
plt.tight_layout()
ax2.legend()
plt.savefig('Klein-Nishina vs data plot', dpi=300)
plt.show()

