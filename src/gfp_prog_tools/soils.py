# -*- coding: utf-8 -*-
"""
Created on Thu Oct 14 14:41:16 2021

@author: g.flood-page
"""

# File containing soil class and sub classes for different soils
import copy
import itertools
import os
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from .core import Set_graph_params, Save_figure, Wrap_linestyle, Wrap_marker

PATM_MPA = 0.101325  # atmospheric pressure [MPa], scales the Taiebat-type bulk modulus so that K is in MPa


# ---------------------------- Bulk modulus equation forms ---------------------------------------
def _K_hardin_drnevich(e, pe, Pref, A, B, C):
    """
    Bulk modulus, Hardin & Drnevich (1972) type expression with 3 parameters.

    Parameters
    ----------
    e : float or np.ndarray
        Void ratio [-].
    pe : float or np.ndarray
        Mean effective stress p', same unit as Pref.
    Pref : float
        Reference pressure, same unit as pe.
    A : float
        Stiffness parameter [MPa].
    B : float
        Void ratio parameter [-].
    C : float
        Pressure exponent [-].

    Returns
    -------
    float or np.ndarray
        Bulk modulus K [MPa].
    """
    # Hardin & Drnevich (1972) type expression: K = A (B - e)^2 / (1 + e) (p'/Pref)^C
    return A*(B-e)**2/(1+e)*(pe/Pref)**C


def _K_taiebat(e, pe, Pref, K0, exponent):
    """
    Bulk modulus, Taiebat-type expression with 2 parameters as proposed in 
    Taiebat, M. & Dafalias, Y. F. SANISAND: Simple anisotropic sand plasticity model. International Journal for Numerical and Analytical Methods in Geomechanics 32, 915–948 (2008).

    Parameters
    ----------
    e : float or np.ndarray
        Void ratio [-].
    pe : float or np.ndarray
        Mean effective stress p', same unit as Pref.
    Pref : float
        Reference pressure, same unit as pe.
    K0 : float
        Dimensionless stiffness parameter [-].
    exponent : float
        Pressure exponent [-].

    Returns
    -------
    float or np.ndarray
        Bulk modulus K [MPa], whatever the unit of pe and Pref.
    """
    # Taiebat-type expression: K = K0 patm (1 + e)/e (p'/Pref)^exponent, with patm in MPa
    return K0*PATM_MPA*(1+e)/e*(pe/Pref)**exponent


def _K_no_void_ratio(e, pe, Pref, D, E):
    """
    Bulk modulus, power law of the pressure only (no effect of void ratio), 2 parameters.

    Parameters
    ----------
    e : float or np.ndarray
        Void ratio [-]. Not used in the expression, only to give the output the shape of e and pe broadcast together.
    pe : float or np.ndarray
        Mean effective stress p', same unit as Pref.
    Pref : float
        Reference pressure, same unit as pe.
    D : float
        Bulk modulus at p' = Pref [MPa].
    E : float
        Pressure exponent [-].

    Returns
    -------
    float or np.ndarray
        Bulk modulus K [MPa].
    """
    # Power law: K = D (p'/Pref)^E, multiplied by ones shaped like e so the output broadcasts like the other forms
    return D*(pe/Pref)**E*np.ones_like(e, dtype=float)


# Registry of the bulk modulus equation forms: key -> function and its parameter names
BULK_MODULUS_MODELS = {
    "hardin_drnevich": {"function": _K_hardin_drnevich, "params": ("A", "B", "C"),
                        "expression": "K = A (B - e)^2/(1 + e) (p'/Pref)^C"},
    "taiebat": {"function": _K_taiebat, "params": ("K0", "exponent"),
                "expression": "K = K0 patm (1 + e)/e (p'/Pref)^exponent"},
    "no_void_ratio": {"function": _K_no_void_ratio, "params": ("D", "E"),
                      "expression": "K = D (p'/Pref)^E"},
}

BULK_MODULUS_PHASES = ("virgin_loading", "unloading")  # loading phases with their own bulk modulus law


def _Check_bulk_modulus_law(model, params):
    """
    Check a bulk modulus law and return its parameters as {name: (value, half-width)}.

    Parameters
    ----------
    model : str
        Key of BULK_MODULUS_MODELS ("hardin_drnevich", "taiebat" or "no_void_ratio").
    params : dict
        {name: (value, half-width)} or {name: value} (half-width then 0) for every
        parameter of the model.

    Returns
    -------
    dict
        {name: (value, half-width)} with float entries.

    Raises
    ------
    ValueError
        If the model is unknown or the parameter names do not match the model.
    """
    if model not in BULK_MODULUS_MODELS:
        raise ValueError(f"Unknown bulk modulus model '{model}'. Choose from {list(BULK_MODULUS_MODELS)}.")
    expected = BULK_MODULUS_MODELS[model]["params"]  # parameter names required by the model
    if set(params) != set(expected):
        raise ValueError(f"Model '{model}' needs parameters {expected}, got {tuple(params)}.")
    checked = {}  # parameters as (value, half-width)
    for name, val in params.items():
        value, half_width = (val if isinstance(val, (tuple, list)) else (val, 0.0))  # value and CI half-width
        checked[name] = (float(value), float(half_width))
    return checked


def _Get_corner_bounds(func, centres, half_widths):
    """
    Bounds of a model output obtained by evaluating it at every combination of the
    lower and upper bounds of its arguments (2**len(centres) "corners"). Valid when the
    model is monotonic in each argument over the intervals considered.

    Parameters
    ----------
    func : callable
        Model, called as func(*args) with one value per entry of centres.
    centres : sequence of float or np.ndarray
        Central value of each argument (arrays are broadcast together by func).
    half_widths : sequence of float or np.ndarray
        Half-width of the interval on each argument (0 for an exact argument).

    Returns
    -------
    mini, maxi : float or np.ndarray
        Lowest and highest model output over all corners (NaN corners ignored).
    """
    # itertools.product: every combination of (lower, upper) bound across the arguments
    corners = itertools.product(*[(c - h, c + h) for c, h in zip(centres, half_widths)])  # iterator of argument tuples
    values = np.array([func(*corner) for corner in corners], dtype=float)  # model output at each corner, stacked on axis 0
    # np.nanmin / np.nanmax: element-wise extrema over the corners, ignoring NaN (e.g. negative pressure to a fractional power)
    return np.nanmin(values, axis=0), np.nanmax(values, axis=0)
# ---------------------------- Soil Class---------------------------------------


class Soil:
    """ Defines general properties of ss"""

    def __init__(s, name, Id=None):
        """
        Create a soil instance.

        Parameters
        ----------
        name : str
            Name of the soil or specimen.
        Id : float, optional
            Density index [-]. None (default): keep the class value (meaningful for sands only).

        Returns
        -------
        None
        """
        s.name = name  # soil or specimen name
        if Id is not None:
            s.Id = Id  # density index [-]

    def Reset(s):
        s.Id = 10000.0  # density index
        s.emax = 0.0  # Max1void index
        s.emin = 0.0  # Min void index
        s.e0 = 0.0
        s.e = 0.0 #void index
        s.n0 = 0.0
        s.n #current porosity
        s.rhos = 2.7e3  # specific mass of the grains [kg/m3]
        s.rhod = 0.0 #Dry mass density
        s.rho = 0.0 #Real mass density
        s.poisson = -1.0  # poisson coefficient
        s.G0 = 0.0  # small strain modulus
        
        

    Id = 0.0  # density index
    emax = 0.0  # Max1void index
    emin = 0.0  # Min void index
    e0 = 0.0
    Ks = 3.6e10 #bulk modulus grains
    e = -1
    n0 = -1
    n = -1
    Cu = 0.0 #granular soi uniformity
    D50 = -1 #median grain size
    rhos = 2.7e3  # specific mass of the grains [kg/m3]
    poisson = -1.0  # poisson coefficient
    G0 = 0.0  # small strain modulus
    rhod = 0.0  # Dry mass density
    rho = 0.0 #Real mass density
    data_origin = "N/A"  # unknown origin of the data
    #error margins
    err_e = -1 #error on e 
    err_rhod = -1 #error on rhod
    err_rhos = 25.0 # estimate error on rhos (kg/m³)
    err_n = -1 # error on n

    def Get_e0(s):  # get initial void index #checked
        """get initial void index"""
        s.e0 = -s.Id*(s.emax-s.emin)+s.emax
        return s.e0

    def Get_n(s, e):  # get porosity from void index #checked
        """get porosity from void index"""
        return e/(1+e)

    def Get_e(s, n):  # get void index from porosity #checked
        """get void index from porosity"""
        return n/(1-n)

    def Get_n_from_rhod(s, rhod, calculate_ci=False, rhodci=[0, 0], rhosci=[0, 0]):
        """
        Porosity from dry density and the specific mass of the grains s.rhos: n = 1 - rhod/rhos.

        Parameters
        ----------
        rhod : float or np.ndarray
            Dry density [kg/m3] (same unit as s.rhos).
        calculate_ci : bool, optional
            If True, also return the bounds of n over the intervals on rhod and rhos (default False).
        rhodci : list of float, optional
            [min, max] of rhod, used if calculate_ci (default [0, 0]).
        rhosci : list of float, optional
            [min, max] of rhos, used if calculate_ci (default [0, 0]).

        Returns
        -------
        float or np.ndarray
            n [-] if calculate_ci is False.
        tuple (n, half-width, mini, maxi)
            If calculate_ci is True; bounds from every combination of the rhod and rhos bounds.
        """
        # Porosity from densities: n = 1 - rhod/rhos
        n = 1-rhod/s.rhos  # porosity [-]
        if not calculate_ci:
            return n
        mini, maxi = _Get_corner_bounds(lambda rd, rs: 1-rd/rs,
                                        [np.mean(rhodci), np.mean(rhosci)],
                                        [np.diff(rhodci)[0]/2, np.diff(rhosci)[0]/2])  # bounds of n [-]
        return n, (maxi-mini)/2, mini, maxi

    def Get_e_from_n(s, n, calculate_ci=False):
        """
        Void ratio from porosity: e = n/(1 - n).

        Parameters
        ----------
        n : float or np.ndarray
            Porosity [-].
        calculate_ci : bool, optional
            If True, also return the bounds of e for n ± s.err_n (default False).

        Returns
        -------
        float or np.ndarray
            e [-] if calculate_ci is False.
        tuple (e, half-width, mini, maxi)
            If calculate_ci is True (e increases with n, so the bounds come from n ± err_n).
        """
        e = n/(1-n)  # void ratio [-]
        if not calculate_ci:
            return e
        mini = (n-s.err_n)/(1-(n-s.err_n))  # lower bound of e
        maxi = (n+s.err_n)/(1-(n+s.err_n))  # upper bound of e
        return e, (maxi-mini)/2, mini, maxi

    def Get_Sw_from_thetaw(s, thetaw, calculate_ci=False, thetawci=[0, 0]):
        """
        Degree of water saturation from volumetric water content and the porosity s.n: Sw = θw/n.

        Parameters
        ----------
        thetaw : float or np.ndarray
            Volumetric water content [-].
        calculate_ci : bool, optional
            If True, also return the bounds of Sw over the intervals on θw (thetawci) and
            n (s.n ± s.err_n) (default False).
        thetawci : list of float, optional
            [min, max] of θw, used if calculate_ci (default [0, 0]).

        Returns
        -------
        float or np.ndarray
            Sw [-] if calculate_ci is False.
        tuple (Sw, half-width, mini, maxi)
            If calculate_ci is True.
        """
        Sw = thetaw/s.n  # degree of water saturation [-]
        if not calculate_ci:
            return Sw
        mini, maxi = _Get_corner_bounds(lambda tw, n: tw/n, [np.mean(thetawci), s.n],
                                        [np.diff(thetawci)[0]/2, s.err_n])  # bounds of Sw [-]
        return Sw, (maxi-mini)/2, mini, maxi

    def Get_Id(s, e):  # get void index from porosity #checked
        """get density index from void ratio"""
        return (s.emax-e)/(s.emax-s.emin)

    def Get_Ku(s, Cf, Cs, Ck, n, calculate_ci=False, Cfci=[0,0], Ckci=[0,0], nci=[0,0]):  # checked
        """
        Get undrained bulk modulus from Cf, Cs, Ck and n
        If calculate_ci, also returns confidence interval calculated based on
        ci from Cf, Ck and n : supposes no error on Cs
        ci must be provided as [min, max]
        When calculating ci : can only compute one value of Ku at a time
        """
        value = 1/((n*Cf+(1-n)*Cs-Cs**2/Ck)/(1+n*Cf/Ck-(1+n)*Cs/Ck)) 
        if calculate_ci==False:
            return value
        else:
            # assert Cfci[0]<Cfci[1] and Ckci[0]<Ckci[1]
            combs = np.zeros((2**3, 3), dtype = float)
            counter = 0
            for i, Cfval in enumerate(Cfci):
                for j, nval in enumerate(nci):
                    for k, Kval in enumerate(Ckci):
                        combs[counter, 0] = Cfval
                        combs[counter, 1] = nval
                        combs[counter, 2] = Kval
                        counter+=1
            calc = 1/((combs[:, 1]*combs[:, 0]+(1-combs[:, 1])*Cs-Cs**2/combs[:, 2])/(1+combs[:, 1]*combs[:, 0]/combs[:, 2]-(1+combs[:, 1])*Cs/combs[:, 2]))  
            mini = np.nanmin(calc, axis = 0)
            maxi = np.nanmax(calc, axis = 0)
            return value, mini, maxi


    def Get_B(s, Cf, Ck, n, Cs = 0, compressible_grains=False):  # checked
        """Get Skempton's B value"""
        if compressible_grains == True:
            return 1/(1+n*(Cf-Cs)/(Ck-Cs))
        else:
            return 1/(1+n*(Cf)/(Ck))

    def Get_K(s, G, poisson, calculate_ci = False, Gmin = 0, Gmax = 0, dpois = 0):  # checked
        """
        Gets the bulk modulus from corresponding shear modulus and poisson ratio
        If calculate_ci is True, returns value, min, max. Uses the ci on parameters defined before
        Supposes that highers error bound given by pe+dpe and lower by pe-dpe
        """
        #tested and validated with error calculation
        # Pref usually taken as atmospheric pressure
        value = 2*G*(1+poisson)/(3*(1-2*poisson))  # drained bulk modulus 
        if calculate_ci==False:
            return  value
        else:
            maxi = np.nanmax(np.array([2*Gmax*(1+(poisson+dpois))/(3*(1-2*(poisson+dpois))), 2*Gmax*(1+(poisson-dpois))/(3*(1-2*(poisson-dpois)))]), axis = 0)
            mini = np.nanmin(np.array([2*Gmin*(1+(poisson+dpois))/(3*(1-2*(poisson+dpois))), 2*Gmin*(1+(poisson-dpois))/(3*(1-2*(poisson-dpois)))]), axis = 0)
            return np.array([value, mini, maxi], dtype = float)
    
    def Get_G(s, K, poisson):
        """Calculate shear modulus from bulk modulus and poisson ratio. No uncertainty calculation is implemented"""
        return 3*K*(1-2*poisson)/(2*(1+poisson)) 

    def Get_M_from_G_K(s, G, K, calculate_ci=False, Gci=[0,0], Kci=[0,0]):
        """
        Gets the bulk modulus from corresponding shear modulus and bulk modulus
        If calculate_ci is True, returns value, min, max. Uses the ci on parameters defined before
        """
        value = K+4/3*G   
        if calculate_ci==False:
            return  value
        else:
            assert Kci[0]<=Kci[1] and Gci[0]<=Gci[1], "Please check that Kci[0]<Kci[1] and Gci[0]<Gci[1]"
            mini = Kci[0]+4/3*Gci[0]
            maxi = Kci[1]+4/3*Gci[1]
            return np.array([value, mini, maxi], dtype = float)

    
    def Get_E_from_G_K(s, G, K, calculate_ci=False, Gci=[0,0], Kci=[0,0]):
        """
        Gets the Young modulus from corresponding shear modulus and bulk modulus
        If calculate_ci is True, returns value, min, max. Uses the ci on parameters defined in additional parameters
        """
        value =  9*K*G/(3*K+G)
        if calculate_ci==False:
            return value
        else:
            combs = np.zeros((2**2, 2), dtype = float)
            counter = 0
            for i, Gval in enumerate(Gci):
                for j, Kval in enumerate(Kci):
                    combs[counter, 0] = Gval
                    combs[counter, 1] = Kval
                    counter+=1
            calc = 9*combs[:, 1]*combs[:, 0]/(3*combs[:, 1]+combs[:, 0])
            mini = np.nanmin(calc, axis = 0)
            maxi = np.nanmax(calc, axis = 0)
            return value, mini, maxi

    def Get_E_from_G_poisson(s, G, poisson, calculate_ci=False, Gci=[0,0], poisci=[0,0]):
        """
        Gets the Young modulus from corresponding shear modulus and bulk modulus
        If calculate_ci is True, returns value, min, max. Uses the ci on parameters defined in additional parameters
        !!! ci calculation has not been tested !!!
        """
        value = 2*G*(1+poisson)
        if calculate_ci==False:
            return value
        else:
            combs = np.zeros((2**2, 2), dtype = float)
            counter = 0
            for i, Gval in enumerate(Gci):
                for j, poisval in enumerate(poisci):
                    combs[counter, 0] = Gval
                    combs[counter, 1] = max(-1, min(0.499999, poisval))
                    counter+=1
            calc = 2*combs[:, 0]*(1+combs[:, 1])
            mini = np.nanmin(calc, axis = 0)
            maxi = np.nanmax(calc, axis = 0)
            return value, mini, maxi


    def Get_K_from_G_M(s, G, M, calculate_ci=False, Gci=[0,0], Mci=[0,0]):
        """
        Gets bulk modulus from shear and oedometric moduli - G and M arrays must have same length
        If calculate_ci is True, returns value, min, max. Uses the ci on parameters defined before. Can only be used on a single value (not an array)
        """
        value = M-4*G/3
        if calculate_ci==False:
            return  value
        else:
            assert Mci[0]<=Mci[1] and Gci[0]<=Gci[1], "Please check that Mci[0]<Mci[1] and Gci[0]<Gci[1]"
            mini = Mci[0]-4/3*Gci[1]
            maxi = Mci[1]-4/3*Gci[0]
            return np.array([value, mini, maxi], dtype = float)
        
    
    def Get_K_from_G_E(s, G, E,  calculate_ci=False, Gci=[0,0], Eci=[0,0], Kmin=1e5):
        """
        Gets bulk modulus from shear and Young moduli - G and E arrays must have same length
        If calculate_ci is True, returns value, min, max. Uses the ci on parameters defined before. Can only be used on a single value (not an array)
        """
        value = E*G/(3*(3*G-E))
        if calculate_ci==False:
            return  value
        else:
            combs = np.zeros((2**2, 2), dtype = float)
            counter = 0
            for i, Gval in enumerate(Gci):
                for j, Eval in enumerate(Eci):
                    combs[counter, 0] = Gval
                    combs[counter, 1] = Eval
                    counter+=1
            calc = combs[:, 1]*combs[:, 0]/(3*(3*combs[:, 0]-combs[:, 1]))
            mini = np.nanmin(calc, axis = 0)
            maxi = np.nanmax(calc, axis = 0)
            return value, mini, maxi

        
    
    def Get_M_from_G_pois(s, G, pois):
        """Gets P-wave modulus from shear modulus and poisson ratio - G and poisson arrays must have same length, or poisson is constant"""
        return 2*G*(1-pois)/(1-2*pois)

    def Get_Sr_from_B(s, B, K, n, Cg, Cw, Cf_model = "Koning"):
        """Returns the Saturationn ratio using fluid compressibility"""
        if Cf_model == "Koning": #simplest
            return (1/(n*K)*(1/B-1)-Cg)/(Cw-Cg)
        else:
            return 1

    def Get_rho_from_Sr(s, n, Sr, rhow): 
        """Returns the density of the soil"""
        return s.rhod+n*Sr*rhow
    
    def Get_rhos_from_Srs(s, Sr, n, rhow): 
        """Returns the density of the soil - duplicate : to be deprecated"""
        return s.rhod+n*Sr*rhow

    def Set_rhod_from_n(s):
        """Returns the dry density of the soil. Soil porosity must be previously defined"""
        s.rhod = (1-s.n)*s.rhos
    
    def Get_rhod_from_n(s, n):
        """Returns the dry density of the soil. Soil porosity must be previously defined"""
        return (1-n)*s.rhos

    def Get_rhod_from_e(s, e):
        """Returns the dry density of the soil. Void ratio(s) do not have to be previously initialised"""
        return s.rhos/(1+e)
    
    def Get_e_from_e0_epsv(s, e0, epsv):
        """Returns the current void ratio from initial e0 and current volumetric strain (with reference to initial state)"""
        return e0-(1+e0)*epsv
    
    def Get_modulus_from_vel(s, vel, calculate_ci = False, rhoci = [0,0], velci = [0,0]):
        """
        Returns soil modulus from wave velocity
        If calculate_ci : returns also the confidence interval
        Need to provide ci for rho and vel : [mini, maxi]
        """
        value = s.rho*vel**2
        if calculate_ci==False:
            return value
        else:
            assert rhoci[0]<=rhoci[1] and velci[0]<=velci[1], "Please check that rhoci[0]<rhoci[1] and velci[0]<velci[1]"
            mini = rhoci[0]*velci[0]**2
            maxi = rhoci[1]*velci[1]**2
            return value, mini, maxi
    
    def Get_vel_from_modulus(s, mod,  calculate_ci = False, rhoci = [0,0], modci = [0,0]):
        """
        Returns wave velocity from soil modulus. Soil density must be defined in soil class
        If calculate_ci : returns also the confidence interval
        Need to provide ci for rho and vel : [mini, maxi]
        """
        value = np.sqrt(mod/s.rho)
        if calculate_ci==False:
            return value
        else:
            assert rhoci[0]<=rhoci[1] and modci[0]<=modci[1], "Please check that rhoci[0]<rhoci[1] and modci[0]<modci[1]"
            mini = np.sqrt(modci[0]/rhoci[1])
            maxi = np.sqrt(modci[1]/rhoci[0])
            return value, mini, maxi
        

    def Get_Cf_from_B(s, B, n, K, Cs=0, calculate_ci = False, 
        ciB = [0,0], cin = [0,0], ciK = [0,0], minCf = 4.19e-10): #verified 06/10/2022
        """"
        Returns fluid compressibility from B value (supposing incompressible grains if Cs=0)
        If calculate_ci = True : calculate resulting confidence interval from ciB, cin and ciK
        For ci interval calculation : B must be a single value, not an array
        maxi value of Cf is 1/Patm
        """
        if Cs==0:
            value = (1/B-1)/(n*K)
        else:
            value = Cs+(1/K-Cs)/n*(1/B-1)
        if calculate_ci==False:
            return value
        else:
            combs = np.zeros((2**3, 3), dtype = float)
            counter = 0
            for i, Bval in enumerate(ciB):
                for j, nval in enumerate(cin):
                    for k, Kval in enumerate(ciK):
                        combs[counter, 0] = Bval
                        combs[counter, 1] = nval
                        combs[counter, 2] = Kval
                        counter+=1
            calc = Cs+(1/combs[:, 2]-Cs)/combs[:, 1]*(1/combs[:, 0]-1)
            #calc = np.where(calc<0, maxKf, calc) # replace negative Cf by Cf of pure water
            mini = max(minCf, np.nanmin(calc, axis = 0))
            maxi = max(minCf, np.nanmax(calc, axis = 0))
            return value, mini, maxi

    def Get_Kf_from_B(s, B, n, K, Cs=0, calculate_ci = False, 
        ciB = [0,0], cin = [0,0], ciK = [0,0], minKf=1e5, maxKf = 2.4e9): #verified 06/10/2022
        """"
        Returns fluid bulk modulus from B value (supposing incompressible grains if Cs=0)
        If calculate_ci = True : calculate resulting confidence interval from ciB, cin and ciK
        For ci interval calculation : B must be a single value, not an array
        ci calculation only programmed with Cs different from 0
        """
        if Cs==0:
            value = 1/((1/B-1)/(n*K))
        else:
            value = 1/(Cs+(1/K-Cs)/n*(1/B-1))
        if calculate_ci==False:
            return value
        else:
            combs = np.zeros((2**3, 3), dtype = float)
            counter = 0
            for i, Bval in enumerate(ciB):
                for j, nval in enumerate(cin):
                    for k, Kval in enumerate(ciK):
                        combs[counter, 0] = Bval
                        combs[counter, 1] = nval
                        combs[counter, 2] = Kval
                        counter+=1
            calc = 1/(Cs+(1/combs[:, 2]-Cs)/combs[:, 1]*(1/combs[:, 0]-1))
            calc = np.where(calc<=0, maxKf, calc) # replace negative Kf by Kf of pure water
            mini = max(minKf, np.nanmin(calc, axis = 0))
            maxi = max(minKf, np.nanmax(calc, axis = 0))
            return min(maxKf, value), mini, maxi

    def Get_Cf_from_B_reuss(s, B, n, K, Pg, Cw, heat_cap, Cf_model_B="Koning"):
        """"Returns acoustic fluid compressibility from B value (supposing incompressible grains) - reuss bound"""
        Sr = s.Get_Sr_from_B(B, K, n, 1/Pg, Cw, Cf_model_B)
        Sr = np.min((np.max((Sr, np.zeros(Sr.size, dtype = float)), axis = 0), np.ones(Sr.size, dtype = float)), axis = 0)
        return Sr*Cw+(1-Sr)*1/(heat_cap*Pg)

    def Get_Cf_from_B_voigt(s, B, n, K, Pg, Cw, heat_cap, Cf_model_B = "Koning"):
        """"Returns acoustic fluid compressibility from B value (supposing incompressible grains) - voigt bound"""
        Sr = s.Get_Sr_from_B(B, K, n, 1/Pg, Cw, Cf_model_B)
        Sr = np.min((np.max((Sr, np.zeros(Sr.size, dtype = float)), axis = 0), np.ones(Sr.size, dtype = float)), axis = 0)
        return 1/(Sr*1/Cw+(1-Sr)*heat_cap*Pg) #np.min((np.max((1/(Sr*1/Cw+(1-Sr)*1/Cg), np.ones(Sr.size, dtype = float)*Cw), axis = 0), np.ones(Sr.size, dtype = float)*Cg), axis = 0) #np.nanmin(np.nanmax((1/(Sr*1/Cw+(1-Sr)*1/Cg), Cw)), Cg)
        
    def Get_mass_layer(s, d, h):
        """Get mass of layer for dry compaction method"""
        e = s.emax-s.Id*(s.emax-s.emin)
        rd = s.rhos/(1+e)
        Vl = h*np.pi*d**2/4
        return rd*Vl
    
    def Get_Kf_from_Ku(s, n, Ku, K, Ks=-1, calculate_ci=False, Kuci=[0,0], nci=[0,0], Kci=[0,0], minKf=1e5, maxKf = 2.4e9):
        """
        Return the fluid bulk modulus from Ku. Ks=-1 if incompressible grains
        If calculate_ci = True : calculate resulting confidence interval from ciKu, cin and ciK
        For ci interval calculation : Ku must be a single value, not an array
        ci calculation only programmed with Ks different from 0
        """
        if Ks==-1:
            value= n*(Ku-K)
        else:
            value = (n*(Ku-K))/(1-(1+n)*K/Ks-(1-n)*Ku/Ks+K*Ku/(Ks**2))
        if calculate_ci==False:
            return value
        else:
            combs = np.zeros((2**3, 3), dtype = float)
            counter = 0
            for i, Kuval in enumerate(Kuci):
                for j, nval in enumerate(nci):
                    for k, Kval in enumerate(Kci):
                        combs[counter, 0] = Kuval
                        combs[counter, 1] = nval
                        combs[counter, 2] = Kval
                        counter+=1
            calc = (combs[:, 1]*(combs[:, 0]-combs[:, 2]))/(1-(1+combs[:, 1])*combs[:, 2]/Ks-(1-combs[:, 1])*combs[:, 0]/Ks+combs[:, 2]*combs[:, 0]/(Ks**2))  
            calc = np.where(calc<=0, minKf, calc)
            mini = max(minKf, np.nanmin(calc, axis = 0))
            maxi = max(value, minKf, np.nanmax(calc, axis = 0))
            return min(maxKf, value), mini, maxi



    def Get_Sr_from_Cf_Cw_Cg(s, Cf, Cw, Cg, maxSr = 1, minSr = 0, calculate_ci=False, Cf_ci = [0,0]):
        """
        Returns saturation ratio Sr from Cw, Cg and Cf
        Boundary conditions 0<=Sr<=1 by default
        If calculate_ci True : also returns confidence interval : only works when given a single Cf as input
        Supposes that the error comes exclusively from Cf
        Cf_ci is [Cfmin, Cfmax] : 
        """
        value = np.minimum(maxSr, np.maximum(minSr, (Cf-Cg)/(Cw-Cg)))
        if calculate_ci==False:
            return value
        else:
            mini = np.minimum(maxSr, np.maximum(minSr, (Cf_ci[1]-Cg)/(Cw-Cg)))
            maxi = np.minimum(maxSr, np.maximum(minSr, (Cf_ci[0]-Cg)/(Cw-Cg)))
            return value, mini, maxi

    def Get_Sr_from_Pg(s, Hcp, Pgsat, Pg, Mg, T):
        """Return saturation ratio estimated from Henry dissolution equilibrium"""
        R = 8.31446261815324  # Ideal g constant [J.K-1.mol-1]
        return np.minimum(1, 1/(1+(Hcp*(Pgsat-Pg)*Mg)/(Mg*Pg/(R*T))))
    
    #Error calculations
    def Calculate_error_Kf(s, n, Ku, K, dn, dKu, dK, Ks=-1, dKs = -1):
        """
        Uses differential calculations to estimate the error on Kf -  Ks = -1 indicates incompressible grains
        Supposes no error on grain bulk modulus
        All equations calculated using sympy, verified using wxMaxima
        """
        if Ks==-1:
            dkfdn = (Ku-K)
            dkfdku = n
            dkfdk = -n
        else:
            dkfdn = n*(-K + Ku)*(K/Ks - Ku/Ks)/(-K*(n + 1)/Ks + K*Ku/Ks**2 + 1 - Ku*(1 - n)/Ks)**2 + (-K + Ku)/(-K*(n + 1)/Ks + K*Ku/Ks**2 + 1 - Ku*(1 - n)/Ks)
            dkfdku = n*(-K + Ku)*(-K/Ks**2 + (1 - n)/Ks)/(-K*(n + 1)/Ks + K*Ku/Ks**2 + 1 - Ku*(1 - n)/Ks)**2 + n/(-K*(n + 1)/Ks + K*Ku/Ks**2 + 1 - Ku*(1 - n)/Ks)
            dkfdk = n*(-K + Ku)*((n + 1)/Ks - Ku/Ks**2)/(-K*(n + 1)/Ks + K*Ku/Ks**2 + 1 - Ku*(1 - n)/Ks)**2 - n/(-K*(n + 1)/Ks + K*Ku/Ks**2 + 1 - Ku*(1 - n)/Ks)
        return dkfdn*dn+dkfdku*dKu+dkfdk*dK
    
    def Calculate_error_Ku_plane_wave(s, dMu, dG):
        """Uses differential calculations to estimate the error on Ku""" 
        return dMu-4*dG/3

    def Calculate_error_modulus_from_velocity(s, vel, rho, dvel, drho):
        """Uses differential calculations to estimate the error on a modulus calculated from velocity""" 
        return vel**2*drho+2*rho*vel*dvel
    
    def Calculate_error_rho(s, n, rhow, Sr, drhod, dn, dSr):
        """
        Uses differential calculations to estimate the error on rho 
        Supposes no error on pure water density
        """ 
        return drhod+rhow*n*dSr+rhow*Sr*dn

    def Calculate_error_porosity(s, e, de):
        """Uses differential calculations to estimate the error on porosity"""
        return 1/((1+e)**2)*de

    def Calculate_error_dry_density(s, e, de):
        """Uses differential calculations to estimate the error on dry density rhod"""
        return -s.rhos/((1+e)**2)*de
    
    def Gassman_hill_p_modulus(s, Cw, Cg, G, Cs, Ck, n, Sr, 
                               calculate_ci=False, 
                               Cwci=[0,0],
                               Cgci=[0,0],
                               Gci=[0,0],
                               Ckci=[0,0],
                               nci=[0,0],
                               Srci=[0,0]
                                ):
        """
        Get Gassman-Hill P-wave modulus from Cw, Cg, G, Cs, Ck, n, Sr
        If calculate_ci, also returns confidence interval calculated based on
        ci from Cw, Cg, G, Ck, n, Sr : supposes no error on Cs
        ci must be provided as [min, max]
        When calculating ci : can only compute one value of Ku at a time
        """
        # M = K+4/3G
        Mgas = (1+n*Cg/Ck-(1+n)*Cs/Ck)/(n*Cg+(1-n)*Cs-Cs**2/Ck)+4/3*G
        Mwater = (1+n*Cw/Ck-(1+n)*Cs/Ck)/(n*Cw+(1-n)*Cs-Cs**2/Ck)+4/3*G
        value = 1/(Sr/Mwater+(1-Sr)/Mgas)
        if calculate_ci==False:
            return value
        else:
            #untested
            Cws = np.zeros(2**6, dtype = float)
            Cgs = np.zeros(2**6, dtype = float)
            Gs = np.zeros(2**6, dtype = float)
            Cks = np.zeros(2**6, dtype = float)
            ns = np.zeros(2**6, dtype = float)
            Srs = np.zeros(2**6, dtype = float)
            counter = 0
            for Cwval in Cwci:
                for Cgval in Cgci:
                    for Gval in Gci:
                        for Ckval in Ckci:
                            for nval in nci:
                                for Srval in Srci:
                                    Cws[counter]=Cwval
                                    Cgs[counter]=Cgval
                                    Gs[counter]=Gval
                                    Cks[counter]=Ckval
                                    ns[counter]=nval
                                    Srs[counter]=Srval
                                    counter+=1

            Mgass = (1+ns*Cgs/Cks-(1+ns)*Cs/Cks)/(ns*Cgs+(1-ns)*Cs-Cs**2/Cks)+4/3*Gs
            Mwaters = (1+ns*Cws/Cks-(1+ns)*Cs/Cks)/(ns*Cws+(1-ns)*Cs-Cs**2/Cks)+4/3*Gs
            values = 1/(Srs/Mwaters+(1-Srs)/Mgass)
            mini = np.nanmin(values, axis = 0)
            maxi = np.nanmax(values, axis = 0)
            return value, mini, maxi

    def get_factor_from_length_unit(s, unit):
        """
        Ratio between a length unit and the metre.

        Parameters
        ----------
        unit : str
            "m", "mm", "µm" (or "um") or "nm".

        Returns
        -------
        float
            Length of one unit in metres.

        Raises
        ------
        ValueError
            If the unit is not in the list above.
        """
        factors = {"m": 1.0, "mm": 1e-3, "µm": 1e-6, "um": 1e-6, "nm": 1e-9}  # unit -> metres
        if unit not in factors:
            raise ValueError(f"Unknown length unit '{unit}'. Choose from {list(factors)}.")
        return factors[unit]

    def plot_granulometry(s, input_file, input_sheet, output_file, fmt="pdf", unit_input="µm", unit_output="µm",
                          figsize=(10, 6), font="Times New Roman"):
        """
        Plot cumulative and discrete grain size distributions from an Excel sheet whose
        first column holds the sieve diameters and each following column the mass retained
        (or passing fraction) of one sample.

        Parameters
        ----------
        input_file : str
            Excel file holding the data.
        input_sheet : str
            Sheet name.
        output_file : str
            Output path without extension; "_cumulative" and "_discrete" are appended.
        fmt : str, optional
            Saved file format and extension (default "pdf").
        unit_input : str, optional
            Diameter unit in the file (default "µm").
        unit_output : str, optional
            Diameter unit on the graph (default "µm").
        figsize : tuple, optional
            Figure size in inches (default (10, 6)).
        font : str, optional
            Graph font (default "Times New Roman").

        Returns
        -------
        tuple of str
            Paths of the cumulative and discrete figures.
        """
        input_rat = s.get_factor_from_length_unit(unit_input)  # input unit in metres
        output_rat = s.get_factor_from_length_unit(unit_output)  # output unit in metres
        Set_graph_params(font=font)
        figs, axes = [], []  # cumulative then discrete figure and axes
        for ylabel in ("Cumulated passing [%]", "Passing [%]"):
            fig, ax = plt.subplots(1, 1, tight_layout=True, figsize=figsize)
            ax.set_xlabel(f"Sieve diameter [{unit_output}]")
            ax.set_ylabel(ylabel)
            ax.grid(visible=True, which="minor", color="lightgrey", linestyle="--")
            ax.grid(visible=True, which="major", color="grey")
            ax.set_xscale("log")
            figs.append(fig)
            axes.append(ax)
        df = pd.read_excel(input_file, sheet_name=input_sheet)  # diameters then one column per sample
        colours = sns.color_palette("colorblind", df.shape[1])  # one colour per sample
        xs = df.iloc[:, 0]*input_rat/output_rat  # diameters in the output unit
        for i, colname in enumerate(df.columns[1:]):
            total_mass = df[colname].sum()  # total of the sample column
            fractions = df[colname]/total_mass*100  # fraction in each class [%]
            cumsum = df[colname].cumsum()/total_mass*100  # cumulated fraction [%]
            for ax, ys in zip(axes, (cumsum, fractions)):
                ax.plot(xs, ys, color=colours[i], linestyle=Wrap_linestyle(i), marker=Wrap_marker(i),
                        markersize=10, label=colname)
        for ax in axes:
            ax.legend()
        folder, name = os.path.split(output_file)  # output folder and file stem
        return (Save_figure(figs[0], folder, f"{name}_cumulative", fmt=fmt, transparent=True),
                Save_figure(figs[1], folder, f"{name}_discrete", fmt=fmt, transparent=True))

# ---------------------------- Sand class---------------------------------------
class Sand(Soil):
    """Class for sands"""
    def __Init__(s, name):
        super().__init__(name)
        Soil.__Init__(s, name)

    def __init__(s, name, Id):
        """
        Create a sand and give it its own copy of the class bulk modulus laws, so that
        Set_bulk_modulus_law on one instance does not change the other instances.

        Parameters
        ----------
        name : str
            Name of the soil.
        Id : float
            Density index [-].

        Returns
        -------
        None
        """
        super().__init__(name, Id)
        s.K_virgin_loading = copy.deepcopy(type(s).K_virgin_loading)  # instance copy of the virgin loading law
        s.K_unloading = copy.deepcopy(type(s).K_unloading)  # instance copy of the unloading law

    G0A = 0. #dimensionless Hardin & Drnevich G0 parameter: G0 = G0A Pref (G0B-e)^2/(1+e) (p'/Pref)^G0C
    dG0A = 0. #error on G0A : 0.95 ci (0 if unknown)
    G0B = 0. #Hardin & Drnevich void ratio parameter [-]
    dG0B = 0. #error on G0B : 0.95 ci (0 if unknown)
    G0C = 0. #Hardin & Drnevich pressure exponent [-]
    dG0C = 0. #error on G0C : 0.95 ci (0 if unknown)
    G0D = 0. #dimensionless parameter, fitting that does not depend on e/Id: G0 = G0D Pref (p'/Pref)^G0E
    dG0D = 0. #error on parameter G0D : 0.95 interval normal law
    G0E = 0. #parameter for fitting that does not depend on e/Id
    dG0E = 0. #error on parameter G0E : 0.95 interval normal law
    Cu = 0. 
    D50 = 0.0
    Ks = 3.7e10 # Bulk modulus grains : Subramaniyanet al. 2015 (for Fontainebleau sandstone)
    # Bulk modulus laws, one per phase: equation form (key of BULK_MODULUS_MODELS), parameters as (value, half-width of 0.95 Student t ci), data source
    # Copied to each instance in __init__, change them with Set_bulk_modulus_law
    K_virgin_loading = {"model": "hardin_drnevich",
                        "params": {"A": (72.8, 0.4), "B": (1.662, 0.003), "C": (0.499, 0.001)},
                        "source": "N/A"}
    K_unloading = {"model": "taiebat",
                   "params": {"K0": (251.67, 0.03), "exponent": (2/3, 0.0)},  # exponent fixed during fitting -> no error
                   "source": "N/A"}
    dpois = 0.0 #error on poisson ratio
    Mcc = 0.0 #Critical state stress ratio in compression
    phics = -1.0 #Critical state friction angle 
    Drc0 = 0.0 #Parameter describing Critical state
    lc = 0.0 #Parameter describing Critical state
    xi = 0.7 #Parameter describing Critical state
    ec0_dm04 = 0.88 #Parameter describing Critical state
    lc_dm04 = 0.0717 #Parameter describing Critical state
    xi_dm04 = 0.236 #Parameter describing Critical state
    g0_dm04 = -1.0 #dimensionless SANISAND04 elastic shear modulus parameter (Get_sanisand04_G0) : -1 = not defined
    dg0_dm04 = 0.0 #error on g0_dm04 : 0.95 ci (0 if unknown)
    Cdr = -1.0 #Parameter Cdr for P2Psand small strain shear modulus
    g0 = -1.0 #Parameter g0 for P2Psand small strain shear modulus
    Cp2p = -1.0 #Parameter Cp2p for P2Psand small strain shear modulus
    h0p2p = -1.0  #Parameter h0 for P2Psand plastic hardening
    #modulus reduction
    gammar = -1.0 #parameter for stokoe type modulus reduction
    alpha_reduction = -1.0 #exponent for stokoe type modulus reduction

    def Get_hardin_drnevich_G0(s, pe, Pref = 101.325, calculate_ci=False, dpe = 0.0, de = 0.0, e=None):
        """
        Small strain shear modulus G0, Hardin & Drnevich (1972) type expression with
        dimensionless parameters G0A, G0B, G0C of the soil class:
        G0 = G0A Pref (G0B - e)^2/(1 + e) (p'/Pref)^G0C.

        Parameters
        ----------
        pe : float or np.ndarray
            Mean effective stress p', same unit as Pref (default kPa).
        Pref : float, optional
            Reference pressure (default atmospheric pressure, 101.325 kPa).
        calculate_ci : bool, optional
            If True, also return the bounds of G0 over the parameter intervals
            (half-widths dG0A, dG0B, dG0C of the soil class, 0 if not given) (default False).
        dpe : float or np.ndarray, optional
            Half-width of the uncertainty on pe (default 0).
        de : float or np.ndarray, optional
            Half-width of the uncertainty on e (default 0).
        e : float or np.ndarray, optional
            Void ratio [-], broadcast against pe. None: the soil's current void ratio s.e (default None).

        Returns
        -------
        float or np.ndarray
            G0 in the unit of Pref (kPa by default) if calculate_ci is False.
        tuple (value, mini, maxi)
            If calculate_ci is True: G0 and its lower and upper bounds, from every combination
            of the interval bounds of G0A, G0B, G0C, e and pe.
        """
        e = np.asarray(s.e if e is None else e, dtype=float)  # void ratio
        pe = np.asarray(pe, dtype=float)  # mean effective stress

        def model(G0A, G0B, G0C, e, pe):
            # Hardin & Drnevich (1972) type expression: G0 = G0A Pref (G0B - e)^2/(1 + e) (p'/Pref)^G0C
            return G0A*Pref*(G0B-e)**2/(1+e)*(pe/Pref)**G0C

        value = model(s.G0A, s.G0B, s.G0C, e, pe)  # small strain shear modulus [unit of Pref]
        if not calculate_ci:
            return value
        mini, maxi = _Get_corner_bounds(model, [s.G0A, s.G0B, s.G0C, e, pe],
                                        [s.dG0A, s.dG0B, s.dG0C, de, dpe])  # bounds of G0 [unit of Pref]
        return value, mini, maxi

    def Get_sanisand04_G0(s, pe, Pref = 101.325, calculate_ci=False, dpe = 0.0, de = 0.0, e=None):
        """
        Elastic shear modulus of the SANISAND04 model (Dafalias & Manzari, 2004), with the
        dimensionless parameter g0_dm04 of the soil class and fixed constants 2.97 and 0.5:
        G = g0 Pref (2.97 - e)^2/(1 + e) (p'/Pref)^0.5.
        Use this (not Get_hardin_drnevich_G0) wherever the shear modulus must match the one of
        the SANISAND04 implementation, e.g. when calibrating its plastic parameters.

        Parameters
        ----------
        pe : float or np.ndarray
            Mean effective stress p', same unit as Pref (default kPa).
        Pref : float, optional
            Reference pressure, atmospheric pressure in SANISAND04 (default 101.325 kPa).
        calculate_ci : bool, optional
            If True, also return the bounds of G over the intervals on g0_dm04 (half-width
            dg0_dm04 of the soil class, 0 if not given), e and pe (default False).
        dpe : float or np.ndarray, optional
            Half-width of the uncertainty on pe (default 0).
        de : float or np.ndarray, optional
            Half-width of the uncertainty on e (default 0).
        e : float or np.ndarray, optional
            Void ratio [-], broadcast against pe. None: the soil's current void ratio s.e (default None).

        Returns
        -------
        float or np.ndarray
            G in the unit of Pref (kPa by default) if calculate_ci is False.
        tuple (value, mini, maxi)
            If calculate_ci is True: G and its lower and upper bounds, from every combination
            of the interval bounds of g0_dm04, e and pe.

        Raises
        ------
        ValueError
            If g0_dm04 is not defined (not positive) for this soil class.
        """
        if not s.g0_dm04 > 0:
            raise ValueError(f"g0_dm04 is not defined for the {type(s).__name__} class.")
        e = np.asarray(s.e if e is None else e, dtype=float)  # void ratio
        pe = np.asarray(pe, dtype=float)  # mean effective stress

        def model(g0, e, pe):
            # Dafalias & Manzari (2004) SANISAND04 elastic shear modulus: G = g0 Pref (2.97 - e)^2/(1 + e) (p'/Pref)^0.5
            return g0*Pref*(2.97-e)**2/(1+e)*(pe/Pref)**0.5

        value = model(s.g0_dm04, e, pe)  # elastic shear modulus [unit of Pref]
        if not calculate_ci:
            return value
        mini, maxi = _Get_corner_bounds(model, [s.g0_dm04, e, pe], [s.dg0_dm04, de, dpe])  # bounds of G [unit of Pref]
        return value, mini, maxi

    def Get_fitted_G0(s, pe, Pref = 101.325, calculate_ci = False, dpe = 0):
        """
        Small strain shear modulus G0, power law of the pressure only (no effect of void ratio),
        with dimensionless parameters G0D, G0E of the soil class: G0 = G0D Pref (p'/Pref)^G0E.

        Parameters
        ----------
        pe : float or np.ndarray
            Mean effective stress p', same unit as Pref (default kPa).
        Pref : float, optional
            Reference pressure (default atmospheric pressure, 101.325 kPa).
        calculate_ci : bool, optional
            If True, also return the bounds of G0 over the parameter intervals
            (half-widths dG0D, dG0E of the soil class) (default False).
        dpe : float or np.ndarray, optional
            Half-width of the uncertainty on pe (default 0).

        Returns
        -------
        float or np.ndarray
            G0 in the unit of Pref (kPa by default) if calculate_ci is False.
        np.ndarray
            If calculate_ci is True: [value, mini, maxi] stacked on the first axis.
        """
        pe = np.asarray(pe, dtype=float)  # mean effective stress

        def model(G0D, G0E, pe):
            # Power law: G0 = G0D Pref (p'/Pref)^G0E
            return G0D*Pref*(pe/Pref)**G0E

        value = model(s.G0D, s.G0E, pe)  # small strain shear modulus [unit of Pref]
        if not calculate_ci:
            return value
        mini, maxi = _Get_corner_bounds(model, [s.G0D, s.G0E, pe], [s.dG0D, s.dG0E, dpe])  # bounds of G0 [unit of Pref]
        return np.array([value, mini, maxi], dtype = float)

    def Get_G0_menq(s, pe, Pref = 101.325):
        """
        Small strain shear modulus G0 from the Menq (2003) correlation. Unlike
        Get_hardin_drnevich_G0, the result is in MPa (published constant 67.1 MPa).

        Parameters
        ----------
        pe : float or np.ndarray
            Mean effective stress p', same unit as Pref (default kPa).
        Pref : float, optional
            Reference pressure (default atmospheric pressure, 101.325 kPa).

        Returns
        -------
        float or np.ndarray
            G0 in MPa. Uses s.Cu (uniformity coefficient), s.D50 (median grain size, mm) and s.e.
        """
        # Menq (2003): G0 = 67.1 Cu^-0.2 e^(-1-(D50/20)^0.75) (p'/Pref)^(0.48 Cu^0.09), in MPa
        return 67.1*s.Cu**(-0.2)*s.e**(-1-(s.D50/20)**0.75)*(pe/Pref)**(0.48*s.Cu**0.09)
    

    def Set_bulk_modulus_law(s, phase, model, params, source="N/A"):
        """
        Set the bulk modulus law of this soil instance for one phase.

        Parameters
        ----------
        phase : str
            "virgin_loading" or "unloading".
        model : str
            Equation form, key of BULK_MODULUS_MODELS:
            "hardin_drnevich" (A, B, C), "taiebat" (K0, exponent) or "no_void_ratio" (D, E).
        params : dict
            {name: (value, half-width)} for every parameter of the model; a bare value
            means a half-width of 0. Half-widths are those of the 0.95 confidence intervals.
        source : str, optional
            Origin of the parameters (default "N/A").

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the phase or model is unknown, or the parameter names do not match the model.
        """
        if phase not in BULK_MODULUS_PHASES:
            raise ValueError(f"Unknown phase '{phase}'. Choose from {BULK_MODULUS_PHASES}.")
        law = {"model": model, "params": _Check_bulk_modulus_law(model, params), "source": source}  # checked law
        setattr(s, f"K_{phase}", law)

    def _Get_bulk_modulus(s, phase, e, pe, model=None, params=None, Pref=101.325,
                          calculate_ci=False, de=0.0, dpe=0.0):
        """
        Bulk modulus from the law stored for a phase, optionally overridden for this call.

        Parameters
        ----------
        phase : str
            "virgin_loading" or "unloading".
        e, pe, Pref, calculate_ci, de, dpe :
            See Get_virgin_loading_bulk_modulus.
        model : str, optional
            Equation form overriding the stored one for this call (params must then be complete).
        params : dict, optional
            Parameters overriding the stored ones for this call: {name: (value, half-width)}.
            With the stored model, only the parameters to change need to be given.

        Returns
        -------
        float, np.ndarray or tuple
            See Get_virgin_loading_bulk_modulus.
        """
        law = getattr(s, f"K_{phase}")  # stored law for the phase
        if model is None or model == law["model"]:
            model = law["model"]  # equation form used
            params = {**law["params"], **(params or {})}  # stored parameters, updated by the overrides
        elif params is None:
            raise ValueError(f"Model '{model}' differs from the stored one: give all its parameters in params.")
        params = _Check_bulk_modulus_law(model, params)  # {name: (value, half-width)}
        func = BULK_MODULUS_MODELS[model]["function"]  # equation of the model
        names = list(params)  # parameter names, in the order used below
        e = np.asarray(e, dtype=float)  # void ratio as array
        pe = np.asarray(pe, dtype=float)  # mean effective stress as array

        def model_func(*args):
            # args = parameter values (in the order of names), then e, then pe
            return func(args[-2], args[-1], Pref, **dict(zip(names, args[:-2])))

        value = model_func(*[params[n][0] for n in names], e, pe)  # bulk modulus [MPa]
        if not calculate_ci:
            return value
        mini, maxi = _Get_corner_bounds(model_func, [params[n][0] for n in names] + [e, pe],
                                        [params[n][1] for n in names] + [de, dpe])  # bounds of K [MPa]
        return value, mini, maxi

    def Get_virgin_loading_bulk_modulus(s, e, pe, model=None, params=None, Pref=101.325,
                                        calculate_ci=False, de=0.0, dpe=0.0):
        """
        Drained bulk modulus on virgin (first) loading, from the law in s.K_virgin_loading
        (Sand default: Hardin & Drnevich (1972) type, K = A (B - e)^2/(1 + e) (p'/Pref)^C).

        Parameters
        ----------
        e : float or np.ndarray
            Void ratio [-].
        pe : float or np.ndarray
            Mean effective stress p', same unit as Pref (default kPa). Broadcast against e.
        model : str, optional
            Equation form for this call only: "hardin_drnevich", "taiebat" or "no_void_ratio".
            None: the stored one.
        params : dict, optional
            Parameters for this call only, {name: (value, half-width)}. None: the stored ones.
        Pref : float, optional
            Reference pressure (default atmospheric pressure, 101.325 kPa).
        calculate_ci : bool, optional
            If True, also return the bounds of K over the parameter intervals (default False).
        de : float or np.ndarray, optional
            Half-width of the uncertainty on e (default 0).
        dpe : float or np.ndarray, optional
            Half-width of the uncertainty on pe (default 0).

        Returns
        -------
        float or np.ndarray
            K in MPa if calculate_ci is False.
        tuple (value, mini, maxi)
            If calculate_ci is True: K and its lower and upper bounds, from every combination
            of the interval bounds of the parameters (stored 0.95 confidence intervals), e and pe.
        """
        return s._Get_bulk_modulus("virgin_loading", e, pe, model=model, params=params, Pref=Pref,
                                   calculate_ci=calculate_ci, de=de, dpe=dpe)

    def Get_unloading_bulk_modulus(s, e, pe, model=None, params=None, Pref=101.325,
                                   calculate_ci=False, de=0.0, dpe=0.0):
        """
        Elastic bulk modulus on unloading, from the law in s.K_unloading
        (Sand default: Taiebat type, K = K0 patm (1 + e)/e (p'/Pref)^exponent).

        Parameters
        ----------
        e : float or np.ndarray
            Void ratio [-].
        pe : float or np.ndarray
            Mean effective stress p', same unit as Pref (default kPa). Broadcast against e.
        model : str, optional
            Equation form for this call only: "hardin_drnevich", "taiebat" or "no_void_ratio".
            None: the stored one.
        params : dict, optional
            Parameters for this call only, {name: (value, half-width)}. None: the stored ones.
        Pref : float, optional
            Reference pressure (default atmospheric pressure, 101.325 kPa).
        calculate_ci : bool, optional
            If True, also return the bounds of K over the parameter intervals (default False).
        de : float or np.ndarray, optional
            Half-width of the uncertainty on e (default 0).
        dpe : float or np.ndarray, optional
            Half-width of the uncertainty on pe (default 0).

        Returns
        -------
        float or np.ndarray
            K in MPa if calculate_ci is False.
        tuple (value, mini, maxi)
            If calculate_ci is True: K and its lower and upper bounds, from every combination
            of the interval bounds of the parameters (stored 0.95 confidence intervals), e and pe.
        """
        return s._Get_bulk_modulus("unloading", e, pe, model=model, params=params, Pref=Pref,
                                   calculate_ci=calculate_ci, de=de, dpe=dpe)

    def Get_modulus_degradation_oztoprak(s, strain, pe, e, Id, Pref = 101.325):
        """
        Use works of Oztoprak & Bolton (2013) : strain can be an array, if so, returns a matrix
        All strains must be given in percentages (x100)
        """
        gammar = 0.01*s.Cu**(-0.3)*(pe/Pref)+0.08*e*Id
        gammae = 0.0002+0.012*gammar
        a=s.Cu**(-0.075)
        #res = np.ones(len(strain), len(pe), dtype = float)
        #res = res*strain
        return 1/(1+(np.maximum(0, ((strain-gammae)/gammar)))**a)
    
    def Get_modulus_degradation_menq(s, strain, pe, Pref = 101.325):
        """
        Use works of Menq (2003) : strain can be an array, if so, returns a matrix
        All strains must be given in percentages (x100)
        """
        gammar = 0.12*s.Cu**(-0.6)*(pe/Pref)**(0.5*s.Cu**(-0.15))
        a = 0.86+0.1*np.log10(pe/Pref) 
        return 1/(1+(np.maximum(0, ((strain)/gammar)))**a)
    
    def Get_modulus_reduction_stokoe(s, strain):
        """
        Get stokoe estimation of modulus reduction curve. Requires that gammar be previously defined in sand class\n
        Parameters:\n
        - strain: engineering strain = 2epsq in absolute value (no percent)
        """
        return 1/(1+(strain/s.gammar)**s.alpha_reduction)
    
    def Get_Wichtmann_damping_ratio(s, GG0):
        """
        Returns damping ratio from GG0 ratio based on works of Wichtmann and Triantafyllidis (2013) for quartz sand
        Requires uniformity coefficient to be declared
        """
        c1 = 0.26-0.074*np.log(s.Cu)
        c2 = -0.59+0.158*np.log(s.Cu)
        return c1*GG0**2+c2*GG0-(c1+c2)
    
    def Get_P2Psand_G0(s, Id, peff, Pref = 101.325):
        """
        Small strain shear modulus from the P2PSand model expression, with the parameters
        g0 (dimensionless), Cdr and Cp2p of the soil class: G0 = g0 (Id + Cdr) Pref (p'/Pref)^Cp2p.

        Parameters
        ----------
        Id : float or np.ndarray
            Density index [-] (not in percent).
        peff : float or np.ndarray
            Mean effective stress p', same unit as Pref (default kPa).
        Pref : float, optional
            Reference pressure (default atmospheric pressure, 101.325 kPa).

        Returns
        -------
        float or np.ndarray
            G0 in the unit of Pref (kPa by default).
        """
        # P2PSand: G0 = g0 (Id + Cdr) Pref (p'/Pref)^Cp2p
        return s.g0*(Id+s.Cdr)*Pref*(peff/Pref)**s.Cp2p
    
    def Get_stress_ratio_from_friction(s, friction, compression = True, calculate_ci=False, ciM = [0,0]):
        """
        returns the stress ratio M corresponding to the given friction angle\n
        Parameters:\n
        - friction: angle, in degrees\n
        - compression : boolean: True if compression and False if extension\n
        """
        fa = np.radians(friction)
        if compression:
            return 6*np.sin(fa)/(3-np.sin(fa))
        else: #extension
            return 6*np.sin(fa)/(3+np.sin(fa))
    
    def Get_phi_from_M(s, M, compression = True, calculate_ci=False, ciM = [0,0]):
        """
        returns the fricion angle corresponding to the stress ratio\n
        Parameters:\n
        - stress ratio M\n
        - compression : boolean: True if compression and False if extension\n
        Returns:\n
        - friction: angle, in degrees\n
        - confidnence interval : mini and maxi
        """
        if compression:
            value = np.degrees(np.arcsin(3*M/(6+M)))
            if calculate_ci:
                Ms = np.array(ciM, dtype = float)
                phis = np.degrees(np.arcsin(3*Ms/(6+Ms)))    
                return value, np.nanmin(phis), np.nanmax(phis)
            else:
                return value
        else: #extension
            value = np.degrees(np.arcsin(3*M/(6-M)))
            if calculate_ci:
                Ms = np.array(ciM, dtype = float)
                phis = np.degrees(np.arcsin(3*Ms/(6-Ms)))    
                return value, np.nanmin(phis), np.nanmax(phis)
            else:
                return value

    def Get_critical_state_pc_p2p(s, Id, Patm = 101325):
        """
        returns the critical state effective stress p'c for a given density ratio\n
        Parameters:\n
        - Id : relative density \n
        - Patm : Atmospheric pressure. Unit of Patm defines unit of p'c
        """
        return Patm*((Id-s.Drc0)/s.lc)**(1/s.xi)
    
    def Get_critical_state_ec_dm04(s, pe, Patm = 101325):
        """
        returns the critical state effective stress p'c for a given density ratio\n
        Parameters:\n
        - pe : Effective stress (in the same unit as Patm) \n
        - Patm : Atmospheric pressure.
        """
        return s.ec0_dm04-s.lc_dm04*(pe/Patm)**s.xi_dm04
    
    def Get_Ir_from_Id_pe(s, Id, pe, Patm=101325):
        """
        Returns Bolton's state parameter Ir calculated from CS line\n
        Parameters:\n
        - Id : relative density \n
        - pe : relative effective stress (in the same unit as Patm)
        - Patm : Atmospheric pressure. Unit of Patm defines unit of p'c
        """
        pc = s.Get_critical_state_pc_p2p(Id, Patm)
        return Id*np.log(pc/pe)
    

# ---------------------------- Fontainebleau class---------------------------------------        

class NE34(Sand):
    """Class for Fontainebleau sand"""

    def __Init__(s, name):
        super().__init__(name)
        Sand.__Init__(s, name)

    emax = 0.87  # Max1void index from Andria-Ntoanina (2011)
    emin = 0.54  # Min void index from Andria-Ntoanina (2011)
    rhos = 2.65e3  # specific mass of the grains [kg/m3]
    poisson = 0.18  # 
    poisson_noId = 0.18
    rhod = 1.68e3  # Andria-Ntoanina (2011)
    Ks = 3.7e10 # Bulk modulus grains : Subramaniyanet al. 2015 (for Fontainebleau sandstone)
    data_origin = "Flood-Page et al. (2022)"  # origin of the data
    D50 = 0.223 #Andria-Ntoanina (2011)
    G0A = 1312.41 #saturated be tests (fitted 132.98 MPa, x1000/101.325 : dimensionless since v0.5.1)
    dG0A = 42.14 #saturated be tests (fitted 4.27 MPa, x1000/101.325)
    G0B = 1.93 #saturated be tests
    dG0B = 0.021 #saturated be tests
    G0C = 0.44 #saturated be tests
    dG0C = 0.02 #saturated be tests
    G0D = 986.73 #parameter for fitting that does not depend on e/Id (fitted 99.98 MPa, x1000/101.325 : dimensionless since v0.5.1)
    dG0D = 2.57 #error on parameter G0D : 0.95 interval normal law (fitted 0.26 MPa, x1000/101.325)
    G0E = 0.52 #parameter for fitting that does not depend on e/Id
    dG0E = 0.005 #error on parameter G0E : 0.95 interval normal law
    Cu = 1.5 #andria
    # Bulk modulus laws from drained consolidation: (value, half-width of 0.95 Student t ci)
    K_virgin_loading = {"model": "hardin_drnevich",
                        "params": {"A": (22.12, 3.63), "B": (2.62, 0.16), "C": (0.6, 0.011)},
                        "source": "Flood-Page et al. (2024) - UC"}
    K_unloading = {"model": "no_void_ratio",
                   "params": {"D": (72.78, 0.15), "E": (0.69, 0.002)},
                   "source": "Flood-Page et al. (2024) - OC - Unloading"}
    dpois = 0.001 # from paper on aic
    Mcc = 1.293 #Critical state stress ratio in compression from my analysis of Benahmed/Azeiteiro papers
    phics = 30.0 #Critical state friction angle from phipeak/psipeak analysis
    #Critical state parameters
    Drc0 = 0.0 #Parameter describing Critical state
    lc = 0.2208 #Parameter describing Critical state
    xi = 0.1582 #Parameter describing Critical state
    ec0_dm04 = 0.88 #Parameter describing Critical state #Hussein Bakri
    lc_dm04 = 0.0717 #Parameter describing Critical state #Hussein Bakri
    xi_dm04 = 0.236 #Parameter describing Critical state #Hussein Bakri
    #Small strain elasticity
    Cdr = 0.68 #Parameter Cdr for P2Psand small strain shear modulus
    g0 = 970 #0.97 #Parameter g0 for P2Psand small strain shear modulus
    Cp2p = 0.44 #Parameter Cp2p for P2Psand small strain shear modulus
    #Bounding and pts
    h0p2p = 0.609 #0.62  #Parameter h0 for P2Psand plastic hardening
    nd = 0.0657 #0.502 # undrained #0.0657 # drained # 0.0152 # parameter controlling position of pts
    nb = 0.0843 #0.077 #0.0925 # parameter controlling position of peak


    def Reset(s):
        s.Id = 10000.0  # default density index
        s.emax = 0.87  # Max1void index
        s.emin = 0.54  # Min void index
        s.e0 = 0.0
        s.n0 = 0.0
        s.rhos = 2.65e3  # specific mass of the grains [kg/m3]
        s.rhod = 1.68e3  # dry mass density of the grains [kg/m3] : hypothesis that density does not change
        s.poisson = 0.18  # poisson coefficient from GFP
        s.poisson_noId = 0.18 # poisson coefficient from GFP - not sensitive to density

    def Get_phip(s, peff, Id):
        return 29.6+5.08*(Id*(5.6+0.58*np.log(peff)-np.log(peff))-0.62)
    
    def Get_li2013_degradation(s, peff, strain):
        """
        Returns the G/G0 ratio calculated by Li et al., 2013 correlation for fontainebleau sand NE34.
        Requires confining pressure peff in kPa and engineering shear strain in absolute value (no %) = 2sqrt(J2) = 2epsq in triaxial conditions
        """
        #To be tested
        if strain==0.:
            return 1.0
        else:
            K = 0.5*(1+np.tanh(np.log((0.000102/strain)**0.613)))
            mdif = 0.34*(1-np.tanh(np.log((0.000556/strain)**0.4)))
            GG0 = K*peff**mdif
            return GG0
        
    def get_li2013_damping(s, GG0):
        """
        Returns the damping percentage (x100) calculated by Li et al., 2013 correlation for fontainebleau sand NE34
        Requires shear modulus degradation GG0
        """
        #To be tested
        return 25.3*(0.513*GG0**2-1.351*GG0+1)


    def Get_G0(s, pe):
        """Get the small strain shear modulus (in Pa) from effective stress (in Pa) - deprecated : use """
        # Hussein Bakri with Andria-Ntoanina (2011) data
        s.G0 = (20.11/(0.5*s.e0**2 + 0.019))*(pe/101300)**0.43*1e6  # set
        return s.G0
        # Equation uses relative pressures in kPa, results in Pa

# ---------------------------- Toyoura class---------------------------------------
class Toyoura(Sand):
    """Class for Toyoura sand"""

    def __Init__(s, name):
        super().__init__(name)
        Sand.__Init__(s, name)

    emax = 0.975  # Max1void index from Tsukamoto et al. (2002)
    emin = 0.616  # Min void index from Tsukamoto et al. (2002)
    rhos = 2.65e3  # specific mass of the grains [kg/m3]
    poisson = 0.25  # poisson coefficient fro Li et al. (2013) : wrong
    Drc0 = -0.1995 #Parameter describing Critical state 
    lc = 0.0735 #Parameter describing Critical state
    xi = 0.6157 #Parameter describing Critical state
    phics = 31.6 #Critical state friction angle from Cheng & Detournay (2021)
    nb = 0.077
    D50 = 0.185 #kido et al. (2020) 0.216 #gu et al. (2013)
    Cu = 1.6 #Kido et al. (2020)
    G0A = 942.51 #Gu et al. (2013) value 95.5 MPa, x1000/101.325 : dimensionless since v0.5.1
    G0B = 2.17 #Gu et al. (2013)
    G0C = 0.41 # Gu et al. (2013)
    # def Reset(s):
    #     s.Id = 10000.0  # default density index
    #     s.emax = 0.975  # Max1void index #Kido et al. (2020)
    #     s.emin = 0.614  # Min void index #Kido et al. (2020)
    #     s.e0 = 0.0
    #     s.n0 = 0.0
    #     s.rhos = 2.65e3  # specific mass of the grains [kg/m3]
    #     s.rhod = 1.68e3  # dry mass density of the grains [kg/m3] : hypothesis that density does not change
    #     s.poisson = 0.25  # poisson coefficient fro Li et al. (2013) : questionnable

class Karlsruhe_fine_sand(Sand):
    """Class for Karlsruhe sand. Data all taker from Wichtmann et Triantafyllidis (2016) unless specified otherwise"""

    def __Init__(s, name):
        super().__init__(name)
        Sand.__Init__(s, name)

    # small strain parameters from Wichtmann, T., Fuentes, W. & Triantafyllidis, T. Inspection of three sophisticated constitutive models based on monotonic and cyclic tests on fine sand: Hypoplasticity vs. Sanisand vs. ISA. Soil Dynamics and Earthquake Engineering 124, 172–183 (2019).
    G0A = 150.0 #dimensionless (DM04 g0 of Wichtmann et al. 2019)
    G0B = 2.97
    G0C = 0.5 
    emax = 1.054  # Max1void index 
    emin = 0.677  # Min void index 
    rhos = 2.65e3  # specific mass of the grains [kg/m3]
    poisson = 0.22  # poisson coefficient 
    Drc0 = -0.13#-0.1995 #Parameter describing Critical state 
    lc = 0.32#0.0735 #Parameter describing Critical state
    xi = 0.205 #0.6157 #Parameter describing Critical state
    nb = 0.1 #0.077
    nd = 0.04
    phics = 32.9 #31.3 #31.4 #30.6 #31.4 #32.68 #Critical state friction angle from same analysis
    ec0_dm04 = 1.10 # Wichtmann et al. (2019) 1.0 #1.103 #0.99 #Parameter describing Critical state
    lc_dm04 = 0.12 # Wichtmann et al. (2019) 0.05 #0.122 #0.05#0.042 #Parameter describing Critical state
    xi_dm04 = 0.21 # Wichtmann et al. (2019) 0.5#0.205 #0.5 #Parameter describing Critical state
    g0_dm04 = 150 #dm04 g0 parameter : fitted from Azeiteiro (2017) data 
    nb_dm04 = 1.58 #drained 1.1 # parameter position bounding surface dm04 :
    nb_dm04_undrained = 1.1 # parameter position bounding surface dm04 :
    nb_dm04_drained = 1.58 # parameter position bounding surface dm04 :
    nd_dm04 = 0.73 # drained parameter position pts surface dm04
    nd_dm04_undrained = 0.8 # undrained parameter position pts surface dm04
    nd_dm04_drained = 0.73 #drained
    Ad0_dm04 =  1.0065 
    h0_dm04 = 1.535
    ch_dm04 =  0.8013

    Cdr = 1.33 #Parameter Cdr for P2Psand small strain shear modulus
    g0 = 202 #Parameter g0 for P2Psand small strain shear modulus
    Cp2p = 0.5 #Parameter Cp2p for P2Psand small strain shear modulus

    # Bulk modulus laws: (value, half-width of 0.95 Student t ci)
    K_virgin_loading = {"model": "hardin_drnevich",
                        "params": {"A": (94.7, 0.7), "B": (1.615, 0.003), "C": (0.471, 0.002)},
                        "source": "N/A"}
    K_unloading = {"model": "taiebat",
                   "params": {"K0": (251.47, 0.03), "exponent": (2/3, 0.0)},  # exponent fixed during fitting -> no error
                   "source": "N/A"}

# ---------------------------- Hostun_rf class---------------------------------------
class HostunRF(Sand):
    """Class for Hostun RF sand"""

    def __Init__(s, name):
        super().__init__(name)
        Sand.__Init__(s, name)

    emax = 1.0  # Max1void index from Benahmed (2001)
    emin = 0.656  # Min void index from Benahmed (2001)
    rhos = 2.65e3  # specific mass of the grains [kg/m3]
    poisson = 0.196 #from correlation used in P2Psand  0.18  # from Azeiteiro et al. 2017
    Ks = 3.7e10 # Bulk modulus grains : Subramaniyanet al. 2015 (for Fontainebleau sandstone)
    Cu = 1.57 #Benahmed 2001
    G0A = 211.79 #data afrom Azeiteiro, GFP fit (fitted 21.46 MPa, x1000/101.325 : dimensionless since v0.5.1)
    dG0A = 6.61 #data afrom Azeiteiro, GFP fit (fitted 0.67 MPa, x1000/101.325)
    G0B = 3.39 #data afrom Azeiteiro, GFP fit
    dG0B = 0.042 #data afrom Azeiteiro, GFP fit
    G0C = 0.49 #data afrom Azeiteiro, GFP fit
    dG0C = 0.04 #data afrom Azeiteiro, GFP fit
    # Virgin loading bulk modulus from consolidation of Tran et al.: (value, half-width of 0.95 ci). Unloading: Sand default
    K_virgin_loading = {"model": "no_void_ratio",
                        "params": {"D": (23.5, 0.9), "E": (0.28, 0.08)},
                        "source": "Tran et al."}
    g0_dm04 = 296 #dm04 g0 parameter : fitted from Azeiteiro (2017) data 
    # G0D = 99.98 #parameter for fitting that does not depend on e/Id
    # dG0D = 0.26 #error on parameter G0D : 0.95 interval normal law
    # G0E = 0.52 #parameter for fitting that does not depend on e/Id
    # dG0E = 0.005 #error on parameter G0E : 0.95 interval normal law
    #Mcc = 1.27 #Critical state stress ratio in compression from my analysis of Benahmed/Azeiteiro papers
    phics = 31.4 #31.3 #31.4 #30.6 #31.4 #32.68 #Critical state friction angle from same analysis
    ec0_dm04 = 1.04 # 1.0 #0.93 # drained 0.97 #Parameter describing Critical state
    lc_dm04 = 0.11 #0.07 #0.007 #drained 0.04#0.042 #Parameter describing Critical state
    xi_dm04 = 0.25 #0.36 #1.2 #drained 0.5 #Parameter describing Critical state
    Drc0 = -0.1 #0.08 #0.077 #0.0 #0.0825 #0.0 #Parameter describing Critical state 
    lc = 0.3 #0.12 #0.122 #0.1132 #0.1983 #0.1217#0.237 #Parameter describing Critical state
    xi = 0.25 #0.5 #0.519 #0.7 #0.3388 #0.4663 #0.32 #Parameter describing Critical state
    Cdr = 1.40 #Parameter Cdr for P2Psand small strain shear modulus
    g0 = 399 #Parameter g0 for P2Psand small strain shear modulus
    Cp2p = 0.49 #Parameter Cp2p for P2Psand small strain shear modulus
    h0p2p = 3.0 #0.2113  #Parameter h0 for P2Psand plastic hardening
    nb = 0.12 # 0.16 #0.10 #0.11 #0.10
    nb_drained = 0.09
    nb_undrained = 0.12
    nd = 0.08 #drained #undrained : 0.09
    nd_drained = 0.01
    nd_undrained = 0.08 
    nb_dm04 = 1.73 #1.59 # parameter position bounding surface dm04 :
    nb_dm04_undrained = 1.73 #1.6 # parameter position bounding surface dm04 :
    nb_dm04_drained = 4.3 ##!!!!!## only GFP data #1.59 # parameter position bounding surface dm04 :
    nd_dm04 = 1.3 # 0.19 #0.19 # undrained parameter position pts surface dm04
    nd_dm04_undrained = 1.3 #1.7 # undrained parameter position pts surface dm04
    nd_dm04_drained = 0.19 #0.19 #drained
    alpha_reduction = 0.996 #goudarzy et al. (2018) : fines content=0
    gammar100 = 1.1e-3 #1.48e-3 #from goudarzy et al. (2018)
    gammar = 1.1e-3  #from goudarzy et al. (2018) for p'=100kPa

    def Set_gammar_Hostun(s, peff, Pref=101.325):
        """Sets and returs modulus reduction parameter gamma_r for Stokoe reduction curve. Uses relation from Goudarzy et al. (2018)"""
        s.gammar = s.gammar100*(peff/Pref)**0.447
        return s.gammar


# ---------------------------- Clay class---------------------------------------
class Clay(Soil):
    """
    Class for clays and fine-grained soils. Adds the water retention (van Genuchten),
    mineralogy, permeability and shear strength attributes used by the volcanic soil
    classes below. Unknown values are -1 (or "N/A" for text).
    """
    rhos = 2.65e3  # specific mass of the grains [kg/m3], generic value for clays
    data_origin = "N/A"  # unknown origin of the data
    # Water retention curve, van Genuchten (1980): θ(s) = θr + (θs - θr)/[1 + (α s)^n]^(1 - 1/n)
    theta_r_vg = -1.0  # residual volumetric water content [-]
    theta_s_vg = -1.0  # saturated volumetric water content [-]
    dtheta_s_vg = 0.0  # half-width of the 0.95 ci on theta_s_vg (0 if unknown)
    alpha_vg = -1.0  # van Genuchten α [1/kPa]
    dalpha_vg = 0.0  # half-width of the 0.95 ci on alpha_vg (0 if unknown)
    n_vg = -1.0  # van Genuchten n [-]
    dn_vg = 0.0  # half-width of the 0.95 ci on n_vg (0 if unknown)
    wrc_recommended_model = "N/A"  # retention model with the lowest AICc ("vG" or "Durner")
    allophane = -1.0  # allophane content, Parfitt & Wilson (1985) [% mass]
    ksat_cm_d = -1.0  # saturated hydraulic conductivity at 20 °C [cm/d]
    # Effective stress shear strength, from the best χ model of the effective-stress analysis
    chi_model = "N/A"  # best χ (effective stress parameter) model
    phi_eff = -1.0  # effective friction angle φ' [deg]
    phi_eff_ci = (np.nan, np.nan)  # 0.95 ci on phi_eff [deg]
    c_eff = -1.0  # effective cohesion c' [kPa]
    c_eff_ci = (np.nan, np.nan)  # 0.95 ci on c_eff [kPa]

    def Get_theta_vg(s, suction):
        """
        Volumetric water content from suction with the class van Genuchten parameters.

        Parameters
        ----------
        suction : float or np.ndarray
            Matric suction [kPa].

        Returns
        -------
        float or np.ndarray
            Volumetric water content θ [-].
        """
        m = 1-1/s.n_vg  # Mualem constraint m = 1 - 1/n
        # van Genuchten (1980): θ = θr + (θs - θr)/[1 + (α s)^n]^m
        return s.theta_r_vg+(s.theta_s_vg-s.theta_r_vg)/(1+(s.alpha_vg*np.asarray(suction, dtype=float))**s.n_vg)**m

    def Get_suction_vg(s, theta):
        """
        Matric suction from volumetric water content, inverse of Get_theta_vg.

        Parameters
        ----------
        theta : float or np.ndarray
            Volumetric water content [-], with theta_r_vg < θ <= theta_s_vg.

        Returns
        -------
        float or np.ndarray
            Matric suction [kPa] (NaN outside the valid range).
        """
        m = 1-1/s.n_vg  # Mualem constraint m = 1 - 1/n
        Se = (np.asarray(theta, dtype=float)-s.theta_r_vg)/(s.theta_s_vg-s.theta_r_vg)  # effective saturation [-]
        Se = np.where((Se > 0) & (Se <= 1), Se, np.nan)  # outside (0, 1]: no solution
        # Inverse van Genuchten: s = (1/α)[Se^(-1/m) - 1]^(1/n)
        return (Se**(-1/m)-1)**(1/s.n_vg)/s.alpha_vg


# ---------------------------- Volcanic soils ---------------------------------------
# Default values from the archive of the volcanic soils project. Paths are relative to
# 06_volcanoes/Drive_maxime; values were computed from these raw files by the scripts of
# 06_volcanoes/Claude_drive_overview (results in its 05_Particle_density, 02_Hydraulic,
# 04_Grain_size, 06_Mineralogy_chemistry and 11_Effective_stress folders).
# Conventions: ± values are half-widths of 0.95 Student t confidence intervals over the
# replicates; err_n and err_e are propagated from err_rhod and err_rhos by evaluating the
# formula at every combination of the bounds; n and e are those of the HYPROP rings
# (undisturbed core samples, field state); D50 and Cu are from laser diffraction after the
# longest sonication recorded (dispersed state).
class Tenerife_volcanic_clay(Clay):
    """Volcanic soils of Tenerife (Canary Islands), horizons A, B and C."""
    data_origin = "Tenerife (Canary Islands), Drive_maxime archive"
    # mean of the 9 pycnometer replicates of A, B and C, recomputed from Maxime's masses in
    # Résultats/Densité/Pycno.xlsx (05_Particle_density/particle_density_long.csv)
    rhos = 2749.0  # specific mass of the grains [kg/m3]
    err_rhos = 43.2  # half-width of the 0.95 Student t ci over the 9 replicates [kg/m3]


class Ecuador_volcanic_clay(Clay):
    """Volcanic soils of the Cayambe volcano (Ecuador), horizons S1, S2 and S3."""
    data_origin = "Cayambe (Ecuador), Drive_maxime archive"
    # mean of the 9 pycnometer replicates of S1, S2 and S3, recomputed from Maxime's masses in
    # Résultats/Densité/Pycno.xlsx (05_Particle_density/particle_density_long.csv)
    rhos = 2537.1  # specific mass of the grains [kg/m3]
    err_rhos = 62.5  # half-width of the 0.95 Student t ci over the 9 replicates [kg/m3]


class Iceland_volcanic_clay(Clay):
    """Volcanic soils of Iceland, horizons HA, D, CN, E, CJ, F, BP, MP, Eb."""
    data_origin = "Iceland, Drive_maxime archive (Nell_Islande)"
    # mean of the 9 pycnometer replicates of D, E and F (the only Iceland horizons measured),
    # recomputed from Maxime's masses in Résultats/Densité/Pycno.xlsx
    # (05_Particle_density/particle_density_long.csv); inherited by HA, CN, CJ, BP, MP, Eb
    rhos = 2740.8  # specific mass of the grains [kg/m3]
    err_rhos = 72.6  # half-width of the 0.95 Student t ci over the 9 replicates [kg/m3]


class Tenerife_A(Tenerife_volcanic_clay):
    """Tenerife horizon A."""
    rhos = 2812.0  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 26-28 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 50.8  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 547.6  # Résultats/Hydro/HYPROP/FichiersBruts_Résultats/HypropFit/Tenerife/{A4full,A5,A6}.bhdx (mean of 3 rings)
    err_rhod = 51.6  # same files
    n = 0.805  # 1 - rhod/rhos
    err_n = 0.022  # propagated from err_rhod, err_rhos
    e = 4.14  # n/(1 - n)
    err_e = 0.58  # propagated from err_rhod, err_rhos
    D50 = 9.89e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/A/2022_05_30_Ech A SON 10 mins.xlsx (mean of 3 runs)
    Cu = 10.02  # same file
    # vG fit on the HYPROP rings above + WP4C points of Résultats/Hydro/HYPROP/Calculs_SWRC.xlsx (ring A4)
    theta_r_vg = 0.0  # fitted at its lower bound (not identifiable)
    theta_s_vg = 0.834  # same fit
    dtheta_s_vg = 0.028  # same fit
    alpha_vg = 0.338  # same fit [1/kPa]
    dalpha_vg = 0.246  # same fit
    n_vg = 1.131  # same fit
    dn_vg = 0.059  # same fit
    wrc_recommended_model = "Durner"  # lowest AICc among vG and Durner fits of the same data
    allophane = 25.7  # Résultats/Minéralo/Extractions/PyroEtOxa_Tenerife.xls (oxalate and pyrophosphate extractions, mean of 3)
    # Best χ model of the effective-stress analysis of the triaxial tests in Résultats/Triax (.res files),
    # suction from the SWRC above (Claude_drive_overview/11_Effective_stress/chi_model_fits.csv)
    chi_model = "alonso_d1"  # same analysis
    phi_eff = 32.4  # same analysis
    phi_eff_ci = (23.8, 38.3)  # same analysis
    c_eff = 15.1  # same analysis
    c_eff_ci = (4.6, 25.7)  # same analysis


class Tenerife_B(Tenerife_volcanic_clay):
    """Tenerife horizon B."""
    rhos = 2748.1  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 5-7 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 44.2  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 817.4  # Résultats/Hydro/HYPROP/FichiersBruts_Résultats/HypropFit/Tenerife/{B4,B5,B6}.bhdx (mean of 3 rings)
    err_rhod = 144.3  # same files
    n = 0.703  # 1 - rhod/rhos
    err_n = 0.057  # propagated from err_rhod, err_rhos
    e = 2.36  # n/(1 - n)
    err_e = 0.67  # propagated from err_rhod, err_rhos
    D50 = 4.11e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/B/2022_05_30_Ech B SON 10 mins.xlsx (mean of 3 runs)
    Cu = 5.65  # same file
    # vG fit on the HYPROP rings above + WP4C points of Résultats/Hydro/HYPROP/Calculs_SWRC.xlsx (ring B4)
    theta_r_vg = 0.0  # fitted at its lower bound (not identifiable)
    theta_s_vg = 0.650  # same fit
    dtheta_s_vg = 0.007  # same fit
    alpha_vg = 0.0368  # same fit [1/kPa]
    dalpha_vg = 0.0115  # same fit
    n_vg = 1.191  # same fit
    dn_vg = 0.073  # same fit
    wrc_recommended_model = "Durner"  # lowest AICc among vG and Durner fits of the same data
    allophane = 3.26  # Résultats/Minéralo/Extractions/PyroEtOxa_Tenerife.xls (mean of 3)
    # Best χ model of the effective-stress analysis of the triaxial tests in Résultats/Triax (.res files)
    # (Claude_drive_overview/11_Effective_stress/chi_model_fits.csv)
    chi_model = "alonso_d2"  # same analysis (next best model within 1.4 AIC: weakly constrained)
    phi_eff = 26.4  # same analysis
    phi_eff_ci = (0.0, 38.0)  # same analysis
    c_eff = 19.6  # same analysis
    c_eff_ci = (-29.8, 69.1)  # same analysis


class Tenerife_C(Tenerife_volcanic_clay):
    """Tenerife horizon C."""
    rhos = 2687.0  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 29-31 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 33.5  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 936.7  # Résultats/Hydro/HYPROP/FichiersBruts_Résultats/HypropFit/Tenerife/{C4,C5,C6}.bhdx (mean of 3 rings)
    err_rhod = 127.5  # same files
    n = 0.651  # 1 - rhod/rhos
    err_n = 0.052  # propagated from err_rhod, err_rhos
    e = 1.87  # n/(1 - n)
    err_e = 0.43  # propagated from err_rhod, err_rhos
    D50 = 3.25e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/C/2022_05_30_Ech C SON 10 mins.xlsx (mean of 3 runs)
    Cu = 6.47  # same file
    # vG fit on the HYPROP rings above + WP4C points of Résultats/Hydro/HYPROP/Calculs_SWRC.xlsx (ring C4)
    theta_r_vg = 0.0  # fitted at its lower bound (not identifiable)
    theta_s_vg = 0.645  # same fit
    dtheta_s_vg = 0.026  # same fit
    alpha_vg = 0.905  # same fit [1/kPa]
    dalpha_vg = 0.728  # same fit
    n_vg = 1.153  # same fit
    dn_vg = 0.071  # same fit
    wrc_recommended_model = "Durner"  # lowest AICc among vG and Durner fits of the same data
    # allophane: not determined (no extraction result for C in PyroEtOxa_Tenerife.xls)
    # Best χ model of the effective-stress analysis of the triaxial tests in Résultats/Triax (.res files)
    # (Claude_drive_overview/11_Effective_stress/chi_model_fits.csv)
    chi_model = "alonso_d1"  # same analysis
    phi_eff = 26.6  # same analysis
    phi_eff_ci = (0.0, 40.2)  # same analysis
    c_eff = 41.5  # same analysis
    c_eff_ci = (17.1, 66.0)  # same analysis


class Ecuador_S1(Ecuador_volcanic_clay):
    """Cayambe horizon S1."""
    rhos = 2460.1  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 8-10 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 88.8  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 1150.0  # Résultats/Hydro/HYPROP/FichiersBruts_Résultats/HypropFit/Equateur/S1-{1..7}.bhdx (mean of 7 rings)
    err_rhod = 81.5  # same files
    n = 0.533  # 1 - rhod/rhos
    err_n = 0.050  # propagated from err_rhod, err_rhos
    e = 1.14  # n/(1 - n)
    err_e = 0.23  # propagated from err_rhod, err_rhos
    D50 = 8.30e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/S1/2022_05_30_Ech 1 SON 10 mins.xlsx (mean of 3 runs)
    Cu = 5.61  # same file
    # vG fit on the HYPROP rings above + WP4C points of Résultats/Hydro/HYPROP/Calculs_SWRC.xlsx (rings S1-1 to S1-7)
    theta_r_vg = 0.0  # fitted at its lower bound (not identifiable)
    theta_s_vg = 0.584  # same fit
    dtheta_s_vg = 0.008  # same fit
    alpha_vg = 0.0155  # same fit [1/kPa]
    dalpha_vg = 0.0032  # same fit
    n_vg = 1.490  # same fit
    dn_vg = 0.156  # same fit
    wrc_recommended_model = "vG"  # lowest AICc among vG and Durner fits of the same data
    allophane = 0.75  # Résultats/Minéralo/Extractions/Oxalate_Ecuador.xlsx + Pyro_Ecuador.xls (1 replicate)


class Ecuador_S2(Ecuador_volcanic_clay):
    """Cayambe horizon S2."""
    rhos = 2517.9  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 11-13 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 105.6  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 1109.1  # Résultats/Hydro/HYPROP/FichiersBruts_Résultats/HypropFit/Equateur/S2-{1..7}.bhdx (mean of 7 rings)
    err_rhod = 23.0  # same files
    n = 0.560  # 1 - rhod/rhos
    err_n = 0.028  # propagated from err_rhod, err_rhos
    e = 1.27  # n/(1 - n)
    err_e = 0.14  # propagated from err_rhod, err_rhos
    D50 = 11.08e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/S2/2022_05_30_Ech 2 SON 10 mins.xlsx (mean of 3 runs)
    Cu = 6.06  # same file
    # vG fit on the HYPROP rings above + WP4C points of Résultats/Hydro/HYPROP/Calculs_SWRC.xlsx (rings S2-1 to S2-7)
    theta_r_vg = 0.0  # fitted at its lower bound (not identifiable)
    theta_s_vg = 0.607  # same fit
    dtheta_s_vg = 0.004  # same fit
    alpha_vg = 0.0133  # same fit [1/kPa]
    dalpha_vg = 0.0016  # same fit
    n_vg = 1.419  # same fit
    dn_vg = 0.070  # same fit
    wrc_recommended_model = "vG"  # lowest AICc among vG and Durner fits of the same data
    allophane = 2.33  # Résultats/Minéralo/Extractions/Oxalate_Ecuador.xlsx + Pyro_Ecuador.xls (mean of 3)


class Ecuador_S3(Ecuador_volcanic_clay):
    """Cayambe horizon S3."""
    rhos = 2633.3  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 14-16 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 23.2  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 1421.8  # Résultats/Hydro/HYPROP/FichiersBruts_Résultats/HypropFit/Equateur/S3-{1..6}.bhdx (mean of 6 rings)
    err_rhod = 63.8  # same files
    n = 0.460  # 1 - rhod/rhos
    err_n = 0.029  # propagated from err_rhod, err_rhos
    e = 0.85  # n/(1 - n)
    err_e = 0.10  # propagated from err_rhod, err_rhos
    D50 = 5.24e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/S3/2022_05_30_Ech 3 SON 10 mins.xlsx (mean of 3 runs)
    Cu = 5.49  # same file
    # vG fit on the HYPROP rings above + WP4C points of Résultats/Hydro/HYPROP/Calculs_SWRC.xlsx (rings S3-1 to S3-6)
    theta_r_vg = 0.0  # fitted at its lower bound (not identifiable)
    theta_s_vg = 0.466  # same fit
    dtheta_s_vg = 0.004  # same fit
    alpha_vg = 0.0297  # same fit [1/kPa]
    dalpha_vg = 0.0073  # same fit
    n_vg = 1.237  # same fit
    dn_vg = 0.080  # same fit
    wrc_recommended_model = "vG"  # lowest AICc among vG and Durner fits of the same data
    allophane = 0.45  # Résultats/Minéralo/Extractions/Oxalate_Ecuador.xlsx + Pyro_Ecuador.xls (mean of 3)


class Iceland_D(Iceland_volcanic_clay):
    """Iceland horizon D (horizon B in Nell's naming)."""
    rhos = 2862.7  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 17-19 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 50.3  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 570.0  # Nell_Islande/backup/résultats/hyprop/{D1,D2,D3}.bhdx (mean of 3 rings)
    err_rhod = 34.2  # same files
    n = 0.801  # 1 - rhod/rhos
    err_n = 0.015  # propagated from err_rhod, err_rhos
    e = 4.02  # n/(1 - n)
    err_e = 0.39  # propagated from err_rhod, err_rhos
    D50 = 8.36e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/2_D.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 6.85  # same file
    # vG fit on the HYPROP rings above + WP4C points of Nell_Islande/backup/résultats/hyprop/Hyprop.xlsx (ring D1)
    theta_r_vg = 0.059  # same fit
    theta_s_vg = 0.756  # same fit
    dtheta_s_vg = 0.014  # same fit
    alpha_vg = 0.445  # same fit [1/kPa]
    dalpha_vg = 0.106  # same fit
    n_vg = 1.303  # same fit
    dn_vg = 0.048  # same fit
    wrc_recommended_model = "Durner"  # lowest AICc among vG and Durner fits of the same data
    allophane = 17.7  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)
    ksat_cm_d = 201.6  # Nell_Islande/backup/résultats/KSAT/KSAT_D4_001.xlsx (falling head, 1 test)


class Iceland_E(Iceland_volcanic_clay):
    """Iceland horizon E (horizon 2AB in Nell's naming)."""
    rhos = 2668.1  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 20-22 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 91.1  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 580.5  # Nell_Islande/backup/résultats/hyprop/{E1,E2,E3}.bhdx (mean of 3 rings)
    err_rhod = 204.5  # same files
    n = 0.782  # 1 - rhod/rhos
    err_n = 0.084  # propagated from err_rhod, err_rhos
    e = 3.60  # n/(1 - n)
    err_e = 2.03  # propagated from err_rhod, err_rhos
    D50 = 9.70e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/4_E.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 6.98  # same file
    # vG fit on the HYPROP rings above + WP4C points of Nell_Islande/backup/résultats/hyprop/Hyprop.xlsx (ring E1)
    theta_r_vg = 0.003  # same fit
    theta_s_vg = 0.800  # same fit
    dtheta_s_vg = 0.030  # same fit
    alpha_vg = 0.166  # same fit [1/kPa]
    dalpha_vg = 0.094  # same fit
    n_vg = 1.264  # same fit
    dn_vg = 0.104  # same fit
    wrc_recommended_model = "vG"  # lowest AICc among vG and Durner fits of the same data
    allophane = 17.1  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)
    ksat_cm_d = 59.3  # Nell_Islande/backup/résultats/KSAT/KSAT_E4_001.xlsx (falling head, 1 test)


class Iceland_F(Iceland_volcanic_clay):
    """Iceland horizon F (horizon 3AB in Nell's naming)."""
    rhos = 2691.6  # Résultats/Densité/Pycno.xlsx, sheet Résultats rows 23-25 (Maxime's pycnometer masses, ρs recomputed with ρw(25 °C) in 05_Particle_density, mean of 3; = Maxime's value ± 0.004 g/cm3)
    err_rhos = 21.9  # half-width of the 0.95 Student t ci over the 3 replicates [kg/m3]
    rhod = 449.2  # Nell_Islande/backup/résultats/hyprop/{F1,F2,F3}.bhdx (mean of 3 rings)
    err_rhod = 23.8  # same files
    n = 0.833  # 1 - rhod/rhos
    err_n = 0.010  # propagated from err_rhod, err_rhos
    e = 4.99  # n/(1 - n)
    err_e = 0.37  # propagated from err_rhod, err_rhos
    D50 = 14.48e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/6_F.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 8.62  # same file
    # vG fit on the HYPROP rings above + WP4C points of Nell_Islande/backup/résultats/hyprop/Hyprop.xlsx (ring F1)
    theta_r_vg = 0.0  # fitted at its lower bound (not identifiable)
    theta_s_vg = 0.868  # same fit
    dtheta_s_vg = 0.024  # same fit
    alpha_vg = 0.371  # same fit [1/kPa]
    dalpha_vg = 0.180  # same fit
    n_vg = 1.183  # same fit
    dn_vg = 0.055  # same fit
    wrc_recommended_model = "vG"  # lowest AICc among vG and Durner fits of the same data
    allophane = 22.7  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)
    ksat_cm_d = 95.7  # Nell_Islande/backup/résultats/KSAT/KSAT_F4_001.xlsx (falling head, 1 test)


class Iceland_HA(Iceland_volcanic_clay):
    """Iceland horizon HA (no pycnometer test: rhos inherited from Iceland_volcanic_clay)."""
    D50 = 10.79e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/1_HA.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 8.45  # same file
    allophane = 18.3  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)


class Iceland_CN(Iceland_volcanic_clay):
    """Iceland horizon CN (no pycnometer test: rhos inherited from Iceland_volcanic_clay)."""
    D50 = 11.54e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/3_CN.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 7.38  # same file
    allophane = 14.0  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)


class Iceland_CJ(Iceland_volcanic_clay):
    """Iceland horizon CJ (no pycnometer test: rhos inherited from Iceland_volcanic_clay)."""
    D50 = 10.55e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/5_CJ.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 5.54  # same file
    allophane = 9.2  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)


class Iceland_BP(Iceland_volcanic_clay):
    """Iceland horizon BP (no pycnometer test: rhos inherited from Iceland_volcanic_clay)."""
    D50 = 17.77e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/7_BP.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 7.20  # same file
    allophane = 20.2  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)


class Iceland_MP(Iceland_volcanic_clay):
    """Iceland horizon MP (no pycnometer test: rhos inherited from Iceland_volcanic_clay)."""
    D50 = 9.82e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/8_MP.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 7.00  # same file
    allophane = 23.2  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)


class Iceland_Eb(Iceland_volcanic_clay):
    """Iceland horizon Eb (no pycnometer test: rhos inherited from Iceland_volcanic_clay)."""
    D50 = 13.20e-3  # [mm] Résultats/Granulo/Laser/RésultatsBruts/Islande/9_Eb.xlsx (sonication time not recorded, 2 min assumed)
    Cu = 7.19  # same file
    allophane = 15.7  # Résultats/Minéralo/Extractions/Oxalate_Islande.xls + Pyro_Islande.xls (pyro row shift corrected)


# Soil code used in the volcanic soils database -> class
VOLCANIC_SOILS = {"A": Tenerife_A, "B": Tenerife_B, "C": Tenerife_C,
                  "S1": Ecuador_S1, "S2": Ecuador_S2, "S3": Ecuador_S3,
                  "D": Iceland_D, "E": Iceland_E, "F": Iceland_F, "HA": Iceland_HA, "CN": Iceland_CN,
                  "CJ": Iceland_CJ, "BP": Iceland_BP, "MP": Iceland_MP, "Eb": Iceland_Eb}
