# -*- coding: utf-8 -*-
"""
2023-10-19
@author: Chip Lab

Fitting functions for general analysis scripts 
"""
# %%
import numpy as np
import math

def saturation_scale(x, x0):
	""" x is OmegaR^2 and x0 is fit 1/e Omega_R^2 """
	return x/x0*1/(1-np.exp(-x/x0))

def one_minus_e(x, A, x0, xc):
	""" x is OmegaR^2 and x0 is fit 1/e Omega_R^2 """
	return A * (1-np.exp(-(x-xc)/x0))

def linear(x, m, b):
	return m*x+b

def parabola(x, A, x0, C):
	return A*(x - x0)**2 + C

def quadratic(x, A, C):
	return A*(x)**2 + C
	
def sqrt(x, A, x0):
	return A*np.sqrt(x-x0)
	
def gaussian(x, A, x0, sigma, C):
	return A * np.exp(-(x-x0)**2/(2*sigma**2)) + C

def dimerlineshape(x, A, x0, sigma, C):
	# everything in MHz
	Gamma = A*np.sqrt(x-x0) * np.exp((-x+x0)/sigma)* np.heaviside(x - x0, 1) + C
	Gamma = np.nan_to_num(Gamma)
	return Gamma

def dimerlineshapezero(x, A, x0, sigma):
	# everything in MHz
	Gamma = A*np.sqrt(x-x0) * np.exp((-x+x0)/sigma)* np.heaviside(x - x0, 1) 
	Gamma = np.nan_to_num(Gamma)
	return Gamma

def lorentzian(x, A, x0, sigma, C):
	return A/((x-x0)**2 + (sigma)**2) + C

def sin(x, A, omega, phi, C):
	return A*np.sin(omega*x - phi) + C

def sin2decay(x, A, omega, phi, C, tau):
	return A*np.exp(-x/tau)*np.sin(omega*x - phi) + C

def sinc2(x, A, x0, sigma, C):
	return A*(np.sinc((x-x0) / sigma)**2) + C
	
def fixedsinc2_bg(x, A, x0, sigma):
	return A*(np.sinc((x-x0) / sigma)**2) 
	
def exponential(x, A, sigma):
	return A*np.exp(-x/sigma)

def RabiLine(x, b, l, m, A, s, j, k, p): 
	return (b**2 / (l**2 + (x - m)**2 ) ) * (A * np.sin(np.sqrt(s**2 + (x - j)**2 ) * k)**2 + p )

def image_light_saturation(ref_count, OD_0, ref_count_scale):
	return OD_0 * (1/ (1 +(ref_count/ref_count_scale)))
	
def Linear(data):
	"""
	Returns:  m*x + b 
	"""
	guess = None
	param_names = ["m", "b"]
	
	return linear, guess, param_names

def Parabola(data, guess=None):
	"""
	Returns:  A*(x - x0)**2 + C
	"""
	if guess is None:
		mean_y = data[:,1].mean()
		max_y = data[:,1].max()
		
		guess = [-(max_y-mean_y), 0, mean_y]
	param_names = ["A", "x0", "C"]
	
	return parabola, guess, param_names

def Quadratic(data, guess=None):
	"""
	Returns:  A*(x - x0)**2 + C
	"""
	if guess is None:
		x_ofmax = data[np.abs(data[:,1]).argmax(),0]
		mean_y = data[:,1].mean()
		max_y = data[:,1].max()
		
		guess = [-(max_y-mean_y), mean_y]
	param_names = ["A", "C"]
	
	return quadratic, guess, param_names


def Sqrt(data):
	"""
	Returns:  A*np.sqrt(x - x0)
	"""
	min_y = data[:,1].min()
	max_y = data[:,1].max()
	
	param_names = ["A", "x0"]
	guess = [max_y-min_y, 0]
	
	return sqrt, guess, param_names

def Gaussian(data, guess=None):
	"""
	Returns:  A * np.exp(-(x-x0)**2/(2*sigma**2)) + C
	"""
	x_ofmin = data[np.abs(data[:,1]).argmin(),0]
	x_ofmax = data[np.abs(data[:,1]).argmax(),0]
	max_x = data[:,0].max()
	min_x = data[:,0].min()
	mean_y = data[:,1].mean()
	max_y = data[:,1].max()
	
	param_names = ["A", "x0", "sigma", "C"]
	guess = [-(max_y-mean_y), x_ofmin, (max_x-min_x)/2, mean_y]

	return gaussian, guess, param_names

def Dimerlineshape(data, guess=None):
	x_ofmin = data[np.abs(data[:,1]).argmin(),0]
	x_ofmax = data[np.abs(data[:,1]).argmax(),0]
	max_x = data[:,0].max()
	min_x = data[:,0].min()
	mean_y = data[:,1].mean()
	max_y = data[:,1].max()
	
	param_names = ["A", "x0", "sigma", "C"]
	guess = [-(max_y-mean_y), x_ofmin, (max_x-min_x)/2, mean_y]

	return dimerlineshape, guess, param_names

def DimerlineshapeZero(data, guess=None):
	x_ofmin = data[np.abs(data[:,1]).argmin(),0]
	x_ofmax = data[np.abs(data[:,1]).argmax(),0]
	max_x = data[:,0].max()
	min_x = data[:,0].min()
	mean_y = data[:,1].mean()
	max_y = data[:,1].max()
	
	param_names = ["A", "x0", "sigma"]
	guess = [-(max_y-mean_y), x_ofmin, (max_x-min_x)/2]

	return dimerlineshapezero, guess, param_names

def NegGaussian(data, guess=None):
	"""
	Returns:  A * np.exp(-(x-x0)**2/(2*sigma**2)) + C
	"""
	if guess is None:
		x_ofmin = data[np.abs(data[:,1]).argmin(),0]
		max_x = data[:,0].max()
		min_x = data[:,0].min()
		mean_y = data[:,1].mean()
		min_y = data[:,1].min()
		guess = [min_y-mean_y, x_ofmin, (max_x-min_x)/10, mean_y]
	
	param_names = ["A", "x0", "sigma", "C"]
	
	return gaussian, guess, param_names

def Lorentzian(data, guess=None):
	"""
	Returns:  A/((x-x0)**2 + (sigma)**2) + C
	"""
	if guess is None:
		x_ofmax = data[np.abs(data[:,1]).argmax(),0]
		max_x = data[:,0].max()
		min_x = data[:,0].min()
		mean_y = data[:,1].mean()
		max_y = data[:,1].max()
		guess = [max_y-mean_y, x_ofmax, (max_x-min_x)/2, mean_y]
	
	param_names = ["A", "x0", "sigma", "C"]
	
	return lorentzian, guess, param_names

def Sin(data, guess=None):
	"""
	Returns: A*np.sin(omega*x - phi) + C
	"""
	if guess is None:
		mean_y = data[:,1].mean()
		max_y = data[:,1].max()
		guess = [max_y-mean_y, 6*2.5, 0, mean_y]
		
	param_names = ["A", "omega", "phi", "C"]
	
	return sin, guess, param_names

def Sin2Decay(data, guess=None):
	"""
	Returns: A*np.exp(-x/tau)*np.sin(omega*x - phi)**2 + C
	"""
	if guess is None:
		mean_y = data[:,1].mean()
		max_y = data[:,1].max()
		guess = [max_y-mean_y, 1, 0, mean_y, 1]
		
	param_names = ["A", "omega", "phi", "C", "tau"]
	
	return sin2decay, guess, param_names

def FixedSinkHz(data, run_freq, p0=None):
    """
    need docstring, and maybe a better way to code this
    t in ms, freq in kHz
    """
    def fixedSinkHz(t, A, p, C):
        omega = run_freq * 2 * np.pi # kHz
        return A*np.sin(omega * t - p) + C

    if p0 == None:
         A = (max(data)-min(data))/2
         C = (max(data)+min(data))/2
         p = np.pi
         p0 = [A, p, C]
	
    param_names = ["A", "p", "C"]

    # rescales phase by pi for label
        # plabel = fit_label(popts, perrs, ["A", "p", "C"])#, units=["", f"$\pi$", ""])

    return fixedSinkHz, p0, param_names

def Sinc(data, guess=None):
	"""
	Returns:   A*np.sinc((x-x0) / sigma) + C
	"""
	if guess is None:
		x_ofmax = data[np.abs(data[:,1]).argmax(),0]
		x_ofmin = data[np.abs(data[:,1]).argmin(),0]
		max_x = data[:,0].max()
		min_x = data[:,0].min()
		mean_y = data[:,1].mean()
		max_y = data[:,1].max()
		guess = [max_y-mean_y, x_ofmin, (max_x-min_x)/2, mean_y]
	
	param_names = ["A", "x0", "sigma", "C"]
	
	def sinc(x, A, x0, sigma, C):
		return A*(np.sinc((x-x0) / sigma)) + C
	return sinc, guess, param_names

def Sinc2(data, guess=None):
	"""
	Returns:   A*np.sinc((x-x0) / sigma))**2 + C
	"""
	if guess is None:
		x_ofmin = data[np.abs(data[:,1]).argmin(),0]
		x_ofmax = data[np.abs(data[:,1]).argmax(),0]
		max_x = data[:,0].max()
		min_x = data[:,0].min()
		mean_y = data[:,1].mean()
		max_y = data[:,1].max()
		guess = [max_y-mean_y, x_ofmax, (max_x-min_x)/2, mean_y]
	
	param_names = ["A", "x0", "sigma", "C"]
	guess = [max_y-mean_y, x_ofmax, (max_x-min_x)/2, mean_y]
	
	return sinc2, guess, param_names

def FixedSinc2(data, sigma):
	"""
	Returns:   A*np.sinc((x-x0) / sigma) + C
	"""
	x_ofmax = data[np.abs(data[:,1]).argmax(),0]
	mean_y = data[:,1].mean()
	max_y = data[:,1].max()
	
	param_names = ["A", "x0", "C"]
	guess = [max_y-mean_y, x_ofmax, mean_y]

	def fixedsinc2(x, A, x0, C):
	# 		sigma=0.0380103777802075 avg value of sigmas from phaseshift using sinc2 np.absolute(plots(Sinc2)[4])
	# 		sigma = 0.054895027020569725 #abs value of sigmas from above and avg np.average(np.absolute(plots(Sinc2)[4]))
		# sigma = 0.04821735158888396		
		return A*(np.sinc((x-x0) / sigma)**2) + C
	
	return fixedsinc2, guess, param_names

def FixedSinc2_bg(data):
	"""
	Returns:   A*np.sinc((x-x0) / sigma)
	"""
	x_ofmax = data[np.abs(data[:,1]).argmax(),0]
	mean_y = data[:,1].mean()
	max_y = data[:,1].max()
	
	param_names = ["A", "x0", "sigma"]
	guess = [max_y-mean_y, x_ofmax, mean_y]
	
	return fixedsinc2_bg, guess, param_names

def MinSinc2(data):
	"""
	Returns:   A*np.sinc((x-x0) / sigma) + C
	"""
	x_ofmin = data[np.abs(data[:,1]).argmin(),0]
	x_ofmax = data[np.abs(data[:,1]).argmax(),0]
	max_x = data[:,0].max()
	min_x = data[:,0].min()
	mean_y = data[:,1].mean()
	max_y = data[:,1].max()
	
	param_names = ["A", "x0", "sigma", "C"]
	guess = [max_y-mean_y, x_ofmin, (max_x-min_x)/2, mean_y]
	
	return sinc2, guess, param_names

def Exponential(data):
	"""
	Returns: A*np.exp(-x/sigma)
	"""
	x_ofmax = data[np.abs(data[:,1]).argmax(),0]
	max_x = data[:,0].max()
	min_x = data[:,0].min()
	mean_y = data[:,1].mean()
	max_y = data[:,1].max()
	
	param_names = ['Amplitude','sigma']
	guess = [max_x - min_x, 1]
	
	return exponential, guess, param_names

def RabiLine(data):
	"""
	Returns:  (b**2 / (l**2 + (x - m)**2 ) ) * (A * np.sin(np.sqrt(s**2 + (x - j)**2 ) * k)**2 + p )
	"""
	param_names = ['b', 'l', 'm', 'A', 's', 'j','k','p']
	guess = [1, 1, 1, 1, 1, 1, 1, 0]
	

	return RabiLine, guess, param_names

def ErfcFit(data):
	"""
	Returns:  A * math.erfc((x - x0) / b ) + C
	"""
	param_names =  ['Amp', 'Center', 'b', 'Offset']
	guess = [1, 1, 1, 0]
	
	def ErfcFit(x, A, x0, b, C):
		return A * math.erfc((x - x0) / b ) + C
	
	return ErfcFit, guess, param_names


def SinplusCos(data):
	"""
	Returns:  A*np.sin(omega*t) + B*np.cos(omega*t) + C
	"""
	param_names = ['Sin Amp', 'Cos Amp', 'Offset']
	guess = [1, 1, 1, 0]
	
	def SinplusCos(t, omega, A, B, C):
		return A*np.sin(omega*t) + B*np.cos(omega*t) + C

	return SinplusCos, guess, param_names

def FixedSin(data, f, guess=None):
	"""
	hard coded frequency
	Returns: A*np.sin(2*pi*f*x - p) + C
	"""
	if guess is None:
		mean_y = data[:,1].mean()
		max_y = data[:,1].max()
		guess = [max_y-mean_y, 0, mean_y]
	
	param_names =  ['Amplitude','phase','offset']
	
	def FixedSin(t, A, p, C):
		omega = f * 2 * np.pi
		return A*np.sin(omega*t - p) + C
	
	return FixedSin, guess, param_names

def ScatteringRate(data, s0=0.1):
	"""
	Returns the scattering rate in MHz for a given detuning in MHz
	"""
	param_names =  ['Atom Number','FMpeak']
	guess = [data[:,1].max(), data[:,0].mean()]
	Gamma = 6.035  # MHz, natural linewidth
	# FM is in MHz/2 since it's double pass AOM
	def scatteringrate(FM, N_0, FMpeak):
		return N_0 * (1/ (1 + s0 + (2*(2*(FMpeak-FM))/Gamma)**2))

	return scatteringrate, guess, param_names

def ImageLightSaturation(data):
	"""
	Returns a functions to fit the image light saturation curve.
	"""
	param_names =  ['OD_0', 'ref_count_scale']
	guess = [data[:,1].max(), data[:,0].mean()]

	return image_light_saturation, guess, param_names

