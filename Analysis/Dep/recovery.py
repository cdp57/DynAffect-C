# %%
import pandas as pd
import numpy as np
from lmfit import Model
# from model_functions import *

# %%
# model fitting function
def happiness_dc(CR_coefficient, EV_coefficient, PE_coefficient, F_factor, Mu, Beta, Alpha, CR, EV, PE, Valid, H_cleaned, num_points=11, return_H=False):
    num_points = int(num_points)
    predictions = np.zeros(num_points)
    lastCR = CR[0]
    lastEV = EV[0]
    lastPE = PE[0]

    # fit each time point
    for i in range(0,num_points):
        k = Valid[i+1]
        CR_sum = 0
        EV_sum = 0
        PE_sum = 0

        # calculate value signaling time series
        for j in range(0,int(k)+1):
            CR_sum += pow(F_factor,(k-j)) * CR[j]
            EV_sum += pow(F_factor,(k-j)) * EV[j]
            PE_sum += pow(F_factor,(k-j)) * PE[j]

        # fitting function
        predictions[i] = (Mu - H_cleaned[i]) * Beta + pow((Mu - H_cleaned[i]), 3) * Alpha + ((CR_sum-lastCR) * CR_coefficient + (EV_sum-lastEV) * EV_coefficient + (PE_sum-lastPE) * PE_coefficient)
        lastCR = CR_sum
        lastEV = EV_sum
        lastPE = PE_sum
        H_cleaned[i+1] = min(max(H_cleaned[i] + predictions[i], 0), 100)
    if return_H:
        return predictions, H_cleaned
    else:
        return predictions

# %%
rng = np.random.default_rng()

# helper function for rejection sampling to ensure positive alpha values
def sample_positive_normal(mean, std_dev, size):
    samples = rng.normal(loc=mean, scale=std_dev, size=size)
    
    # Check if any values are less than or equal to 0
    mask = samples <= 0
    
    # Resample only the negative slots until they are all positive
    while np.any(mask):
        samples[mask] = rng.normal(loc=mean, scale=std_dev, size=np.sum(mask))
        mask = samples <= 0
        
    return samples


def parameter_recovery(input, num_points=11):
    print(f"Parameter recovery for: {input}")
    df = pd.read_csv(input)[:200]  # Load your dataset

    CR = [np.fromstring(s.strip("[]"), sep=" ") for s in df['CR'].astype(str)]  # Convert string representation of lists to actual lists
    EV = [np.fromstring(s.strip("[]"), sep=" ") for s in df['EV'].astype(str)]  # Convert string representation of lists to actual lists
    PE = [np.fromstring(s.strip("[]"), sep=" ") for s in df['PE'].astype(str)]  # Convert string representation of lists to actual lists
    H = [np.fromstring(s.strip("[]"), sep=" ") for s in df['H'].astype(str)]
    H_first = [h[0] for h in H]

    CR_coefficient = np.random.uniform(low=-0.2, high=0.2, size=len(df))
    EV_coefficient = np.random.uniform(low=-0.2, high=0.2, size=len(df))
    PE_coefficient = np.random.uniform(low=-0.2, high=0.2, size=len(df))
    F_factor = np.random.uniform(low=0, high=1, size=len(df))
    Beta = np.random.uniform(low=-0.2, high=0.2, size=len(df))
    Alpha = np.random.uniform(low=0, high=0.001, size=len(df))
    # the first happiness rating is an empirical value
    # the baseline is set to within 5 points of the first value to prevent the trajectory from diverging immediately
    Mu = [min(max(np.random.uniform(low=h-5, high=h+5), 5), 95) for h in H_first]

    print(CR_coefficient[0], EV_coefficient[0], PE_coefficient[0], F_factor[0], Mu[0], Beta[0], Alpha[0])

    # fit model
    CR_coefficient_fit, EV_coefficient_fit, PE_coefficient_fit, F_factor_fit, Mu_fit, Beta_fit, Alpha_fit = [], [], [], [], [], [], []

    for i in range(len(df)):

        print(f"Fitting model for row {i+1}/{len(df)}")

        # generate outputs
        H_cleaned = H[i][~np.isnan(H[i])]
        print(H_cleaned)
        H_change = []
        for s in range(1, len(H_cleaned)):
            H_change.append(H_cleaned[s]-H_cleaned[s-1])
        valid = []
        for s, k in enumerate(H[i]):
            if ~np.isnan(k):
                valid.append(int(s))
        H_out, H_gen = happiness_dc(CR_coefficient[i], EV_coefficient[i], PE_coefficient[i], F_factor[i], Mu[i], Beta[i], Alpha[i], CR[i], EV[i], PE[i], valid, H_cleaned, num_points=num_points, return_H=True)
        # H_real = happiness_dc(df['Certain Reward'][i], df['Expected Value'][i], df['Prediction Error'][i], df['Forgetting Factor'][i], df['Baseline'][i], df['Linear Attraction'][i], df['Cubic Attraction'][i], CR[i], EV[i], PE[i], valid, H_cleaned, num_points=num_points)

        # residuals = np.abs(H_real - H_change)
        # residuals = H_real - H_change
        # mean_residual = np.mean(residuals)
        # std_residual = np.std(residuals)
        H_out += 0  # add noise
        print(H_out)

        # direction = [1 if np.random.random() > 0.5 else -1 for _ in range(len(H_change))]
        # H_out += direction * np.random.normal(loc=mean_residual, scale=std_residual, size=len(H_out))  # add noise

        # recover results
        gmodel = Model(happiness_dc, independent_vars=['CR', 'EV', 'PE', 'Valid', 'H_cleaned', 'num_points'])
        params = gmodel.make_params(CR_coefficient=0.05, EV_coefficient=0.05, PE_coefficient=0.1, Mu = 50, F_factor=0.5, Beta = 0.5, Alpha=0)
        params['CR_coefficient'].set(min = -1, max = 1)
        params['EV_coefficient'].set(min = -1, max = 1)
        params['PE_coefficient'].set(min = -1, max = 1)
        params['Mu'].set(min = 1, max = 99)
        params['F_factor'].set(min = 0, max = 1)
        params['Beta'].set(min = -5, max = 5)
        params['Alpha'].set(min = 0, max = 1)
        result = gmodel.fit(H_out, params, CR = CR[i], EV=EV[i], PE=PE[i], Valid=valid, H_cleaned=H_gen, num_points=num_points)

        CR_coefficient_fit.append(result.params['CR_coefficient'].value)
        EV_coefficient_fit.append(result.params['EV_coefficient'].value)
        PE_coefficient_fit.append(result.params['PE_coefficient'].value)
        Mu_fit.append(result.params['Mu'].value)
        F_factor_fit.append(result.params['F_factor'].value)
        Beta_fit.append(result.params['Beta'].value)
        Alpha_fit.append(result.params['Alpha'].value)

    print("CR_coefficient correlation: ", np.corrcoef(CR_coefficient, CR_coefficient_fit)[0, 1])
    print("EV_coefficient correlation: ", np.corrcoef(EV_coefficient, EV_coefficient_fit)[0, 1])
    print("PE_coefficient correlation: ", np.corrcoef(PE_coefficient, PE_coefficient_fit)[0, 1])
    print("Mu correlation: ", np.corrcoef(Mu, Mu_fit)[0, 1])
    print("F_factor correlation: ", np.corrcoef(F_factor, F_factor_fit)[0, 1])
    print("Beta correlation: ", np.corrcoef(Beta, Beta_fit)[0, 1])
    print("Alpha correlation: ", np.corrcoef(Alpha, Alpha_fit)[0, 1])

# %%
parameter_recovery('../Outputs/Lmfit_DC_Dif.csv')
parameter_recovery('../Outputs/Lmfit_Replication_DC_Dif.csv', num_points=59)


