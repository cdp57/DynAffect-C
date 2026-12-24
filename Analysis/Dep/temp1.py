# %%
import pandas as pd
import numpy as np
from lmfit import Model
from matplotlib import pyplot as plt
# from model_functions import *

# %%
# model fitting function
rng = np.random.default_rng(seed=0)  # Set a seed for reproducibility
def happiness_dc(CR_coefficient, EV_coefficient, PE_coefficient, F_factor, Mu, Beta, Alpha, CR, EV, PE, Valid, H_cleaned, num_points=11, return_H=False, noise=0.0):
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
        if noise > 1e-6:
            predictions[i] = (Mu - H_cleaned[i]) * Beta + pow((Mu - H_cleaned[i]), 3) * Alpha + ((CR_sum-lastCR) * CR_coefficient + (EV_sum-lastEV) * EV_coefficient + (PE_sum-lastPE) * PE_coefficient) + rng.normal(0, noise)
        else:
            predictions[i] = (Mu - H_cleaned[i]) * Beta + pow((Mu - H_cleaned[i]), 3) * Alpha + ((CR_sum-lastCR) * CR_coefficient + (EV_sum-lastEV) * EV_coefficient + (PE_sum-lastPE) * PE_coefficient)
        lastCR = CR_sum
        lastEV = EV_sum
        lastPE = PE_sum
        if return_H:
            H_cleaned[i+1] = min(max(H_cleaned[i] + predictions[i], 0), 100)
            # predictions[i] = H_cleaned[i+1] - H_cleaned[i]
    if return_H:
        return predictions, H_cleaned
    else:
        return predictions

# %%
# helper function for rejection sampling to ensure positive alpha values
def sample_positive_normal(mean, std_dev, size):
    samples = rng.normal(loc=mean, scale=std_dev, size=size)
    mask = samples <= 0
    while np.any(mask):
        samples[mask] = rng.normal(loc=mean, scale=std_dev, size=np.sum(mask))
        mask = samples <= 0
    return samples

def parameter_recovery(input, num_points=11, max_attempts=5000):
    print(f"Parameter recovery for: {input}")
    df = pd.read_csv(input)[:1000]  # Load your dataset

    CR = [np.fromstring(s.strip("[]"), sep=" ") for s in df['CR'].astype(str)]
    EV = [np.fromstring(s.strip("[]"), sep=" ") for s in df['EV'].astype(str)]
    PE = [np.fromstring(s.strip("[]"), sep=" ") for s in df['PE'].astype(str)]
    H = [np.fromstring(s.strip("[]"), sep=" ") for s in df['H'].astype(str)]
    H_cleaned = [h[~np.isnan(h)] for h in H]
    H_diff = [[H_cleaned[i][j+1] - H_cleaned[i][j] for j in range(len(H_cleaned[i])-1)] for i in range(len(H_cleaned))]
    H_first = [h[0] for h in H_cleaned]
    valid = [[int(s) for s, k in enumerate(H[i]) if not np.isnan(k)] for i in range(len(H))]

    CR_orig = df['Certain Reward'].values.astype(float)
    EV_orig = df['Expected Value'].values.astype(float)
    PE_orig = df['Prediction Error'].values.astype(float)
    Mu_orig = df['Baseline'].values.astype(float)
    F_factor_orig = df['Forgetting Factor'].values.astype(float)
    Beta_orig = df['Linear Attraction'].values.astype(float)
    Alpha_orig = df['Cubic Attraction'].values.astype(float)


    # Store accepted ground-truth parameters
    CR_coefficient_true, EV_coefficient_true, PE_coefficient_true = [], [], []
    F_factor_true, Mu_true, Beta_true, Alpha_true = [], [], [], []

    residuals = []

    def sample_parameters(h0):
        cr_c = rng.uniform(low=-0.2, high=0.2)
        ev_c = rng.uniform(low=-0.2, high=0.2)
        pe_c = rng.uniform(low=-0.2, high=0.2)
        f_fac = rng.uniform(low=0, high=1)
        beta = rng.uniform(low=-1, high=1)
        alpha = rng.uniform(low=0, high=0.01)
        mu = min(max(rng.uniform(low=h0 - 5, high=h0 + 5), 5), 95)  
        # mu = rng.uniform(low=5, high=95)  # Sample Mu uniformly between 5 and 95
        return cr_c, ev_c, pe_c, f_fac, mu, beta, alpha

    for i in range(len(df)):

        H_orig_model = happiness_dc(
            CR_orig[i], EV_orig[i], PE_orig[i], F_factor_orig[i], Mu_orig[i], Beta_orig[i], Alpha_orig[i],
            CR[i], EV[i], PE[i], valid[i], H_cleaned[i].copy(),
            num_points=num_points, return_H=False, noise=0
        )

        residuals.extend(H_orig_model-H_diff[i])

        h0 = H_first[i]

        cr_c, ev_c, pe_c, f_fac, mu, beta, alpha = sample_parameters(h0) 

        # Save accepted ground-truth parameters
        CR_coefficient_true.append(cr_c)
        EV_coefficient_true.append(ev_c)
        PE_coefficient_true.append(pe_c)
        F_factor_true.append(f_fac)
        Mu_true.append(mu)
        Beta_true.append(beta)
        Alpha_true.append(alpha)  

    print('Residuals mean:', np.mean(residuals))
    print('Residuals std:', np.std(residuals))


    for noise in [0.0, np.std(residuals)]:  # Use the standard deviation of residuals as noise level
        for noise_obs in [0.0, np.std(residuals)]:  # Use the standard deviation of residuals as observation noise level

            # Store fitted parameters
            CR_coefficient_fit, EV_coefficient_fit, PE_coefficient_fit = [], [], []
            F_factor_fit, Mu_fit, Beta_fit, Alpha_fit = [], [], [], []

            rejected_rows = 0

            rejections = []

            for i in range(len(df)):
                # if i % 50 == 0:
                    # print(f"Fitting model for row {i+1}/{len(df)}")

                # Rejection sampling: draw parameter sets until the simulated trajectory is valid
                found_valid = False
                for attempt in range(max_attempts):

                    H_out, H_gen = happiness_dc(
                        CR_coefficient_true[i], EV_coefficient_true[i], PE_coefficient_true[i], F_factor_true[i], Mu_true[i], Beta_true[i], Alpha_true[i],
                        CR[i], EV[i], PE[i], valid[i], H_cleaned[i].copy(),
                        num_points=num_points, return_H=True, noise=noise
                    )

                    # Check stability conditions:
                    # 1. No NaN/inf values
                    # 2. Predicted changes stay within possible bounds ([-100, 100])
                    # 3. Avoid trajectories that are 0/100 clipped repeatedly
                    if (
                        noise >= 1e-6 or
                        noise_obs >= 1e-6 or
                        (np.all(np.isfinite(H_out))
                        and np.max(np.abs(H_out)) <= 100
                        and np.sum((H_gen == 0) | (H_gen == 100)) <= 2)
                    ):
                        found_valid = True
                        rejections.append(attempt)
                        break

                    cr_c, ev_c, pe_c, f_fac, mu, beta, alpha = sample_parameters(H_first[i])  # Resample parameters for the next iteration
                    CR_coefficient_true[i] = cr_c
                    EV_coefficient_true[i] = ev_c
                    PE_coefficient_true[i] = pe_c
                    F_factor_true[i] = f_fac
                    Mu_true[i] = mu
                    Beta_true[i] = beta
                    Alpha_true[i] = alpha

                if not found_valid:
                    rejected_rows += 1
                    print(f"Row {i+1} rejected after {max_attempts} attempts.")
                    continue  # Skip to the next row

                # if len(CR_coefficient_true) == 1:
                #     print("First accepted params:", cr_c, ev_c, pe_c, f_fac, mu, beta, alpha)

                if noise_obs > 1e-6:
                    diff = rng.normal(0, noise_obs, size=H_gen.shape)
                    H_out += diff[1:] - diff[:-1]   # exact difference of the unclipped noise
                    H_gen = np.clip(H_gen + diff, 0, 100)  # clip only the state array
                # print(H_out)

                # recover results (pass a copy of H_gen so lmfit doesn't mutate it across iterations)
                gmodel = Model(happiness_dc, independent_vars=['CR', 'EV', 'PE', 'Valid', 'H_cleaned', 'num_points'])
                params = gmodel.make_params(
                    CR_coefficient=0.05, EV_coefficient=0.05, PE_coefficient=0.1,
                    Mu=50, F_factor=0.5, Beta=0.5, Alpha=0
                )
                params['CR_coefficient'].set(min=-1, max=1)
                params['EV_coefficient'].set(min=-1, max=1)
                params['PE_coefficient'].set(min=-1, max=1)
                params['Mu'].set(min=1, max=99)
                params['F_factor'].set(min=0, max=1)
                params['Beta'].set(min=-5, max=5)
                params['Alpha'].set(min=0, max=1)

                result = gmodel.fit(
                    H_out, params,
                    CR=CR[i], EV=EV[i], PE=PE[i], Valid=valid[i],
                    H_cleaned=H_gen.copy(), num_points=num_points
                )

                CR_coefficient_fit.append(result.params['CR_coefficient'].value)
                EV_coefficient_fit.append(result.params['EV_coefficient'].value)
                PE_coefficient_fit.append(result.params['PE_coefficient'].value)
                Mu_fit.append(result.params['Mu'].value)
                F_factor_fit.append(result.params['F_factor'].value)
                Beta_fit.append(result.params['Beta'].value)
                Alpha_fit.append(result.params['Alpha'].value)

            print(f"noise: {noise}, noise_obs: {noise_obs}")
            print(f"Completed {len(CR_coefficient_true)}/{len(df)} rows ({rejected_rows} skipped).")
            print("CR_coefficient correlation: ", np.corrcoef(CR_coefficient_true, CR_coefficient_fit)[0, 1])
            print("EV_coefficient correlation: ", np.corrcoef(EV_coefficient_true, EV_coefficient_fit)[0, 1])
            print("PE_coefficient correlation: ", np.corrcoef(PE_coefficient_true, PE_coefficient_fit)[0, 1])
            print("Mu correlation: ", np.corrcoef(Mu_true, Mu_fit)[0, 1])
            print("F_factor correlation: ", np.corrcoef(F_factor_true, F_factor_fit)[0, 1])
            print("Beta correlation: ", np.corrcoef(Beta_true, Beta_fit)[0, 1])
            print("Alpha correlation: ", np.corrcoef(Alpha_true, Alpha_fit)[0, 1])
            print("Average number of rejections:", np.mean(rejections) if rejections else 0)

            if num_points ==11 and noise == 0.0 and noise_obs == 0.0:
                plt.scatter(CR_coefficient_true, CR_coefficient_fit, marker='o')
                plt.xlabel("True CR Coefficient")
                plt.ylabel("Fitted CR Coefficient")
                plt.title(f"CR Coefficient vs True (Noise: {noise}, Noise Obs: {noise_obs})")
                plt.show()
                plt.scatter(EV_coefficient_true, EV_coefficient_fit, marker='o')
                plt.xlabel("True EV Coefficient")
                plt.ylabel("Fitted EV Coefficient")
                plt.title(f"EV Coefficient vs True (Noise: {noise}, Noise Obs: {noise_obs})")
                plt.show()
                plt.scatter(PE_coefficient_true, PE_coefficient_fit, marker='o')
                plt.xlabel("True PE Coefficient")
                plt.ylabel("Fitted PE Coefficient")
                plt.title(f"PE Coefficient vs True (Noise: {noise}, Noise Obs: {noise_obs})")
                plt.show()
                plt.scatter(Mu_true, Mu_fit, marker='o')
                plt.xlabel("True Mu")
                plt.ylabel("Fitted Mu")
                plt.title(f"Mu vs True (Noise: {noise}, Noise Obs: {noise_obs})")
                plt.show()
                plt.scatter(F_factor_true, F_factor_fit, marker='o')
                plt.xlabel("True F Factor")
                plt.ylabel("Fitted F Factor")
                plt.title(f"F Factor vs True (Noise: {noise}, Noise Obs: {noise_obs})")
                plt.show()
                plt.scatter(Beta_true, Beta_fit, marker='o')
                plt.xlabel("True Beta")
                plt.ylabel("Fitted Beta")
                plt.title(f"Beta vs True (Noise: {noise}, Noise Obs: {noise_obs})")
                plt.show()
                plt.scatter(Alpha_true, Alpha_fit, marker='o')
                plt.xlabel("True Alpha")
                plt.ylabel("Fitted Alpha")
                plt.title(f"Alpha vs True (Noise: {noise}, Noise Obs: {noise_obs})")
                plt.show()


            # from scipy.stats import spearmanr
            # print("Mu spearman:", spearmanr(Mu_true, Mu_fit).correlation)
            # print("Mu at bounds (<=1.01 or >=98.99):", np.sum((np.array(Mu_fit) <= 1.01) | (np.array(Mu_fit) >= 98.99)))
            # print("Alpha at 0 (<=1e-6):", np.sum(np.array(Alpha_fit) <= 1e-6))

# %%
parameter_recovery('../Outputs/Lmfit_DC_Dif.csv')
parameter_recovery('../Outputs/Lmfit_Replication_DC_Dif.csv', num_points=59)

# %%
# # %%
# import pandas as pd
# import numpy as np
# from lmfit import Model

# # %%
# # model fitting function (generative, orthogonalized Chebyshev basis)
# def happiness_dc(
#     CR_coefficient, EV_coefficient, PE_coefficient, F_factor, Mu, Beta_orth, Alpha_orth,
#     CR, EV, PE, Valid, H_cleaned, num_points=11, L=100.0, return_H=False
# ):
#     num_points = int(num_points)
#     predictions = np.zeros(num_points)
#     H_sim = H_cleaned.copy()  # prevent lmfit from mutating input across iterations

#     lastCR = CR[0]
#     lastEV = EV[0]
#     lastPE = PE[0]

#     # fit each time point
#     for i in range(0, num_points):
#         k = int(Valid[i + 1])
#         CR_sum = 0.0
#         EV_sum = 0.0
#         PE_sum = 0.0

#         # calculate value signaling time series
#         for j in range(0, k + 1):
#             decay = pow(F_factor, (k - j))
#             CR_sum += decay * CR[j]
#             EV_sum += decay * EV[j]
#             PE_sum += decay * PE[j]

#         # orthogonalized Chebyshev attraction term (T1 and T3)
#         z = (Mu - H_sim[i]) / L
#         attraction = Beta_orth * z + Alpha_orth * (4 * (z ** 3) - 3 * z)

#         task_term = (
#             (CR_sum - lastCR) * CR_coefficient
#             + (EV_sum - lastEV) * EV_coefficient
#             + (PE_sum - lastPE) * PE_coefficient
#         )

#         predictions[i] = attraction + task_term
#         lastCR = CR_sum
#         lastEV = EV_sum
#         lastPE = PE_sum
#         H_sim[i + 1] = min(max(H_sim[i] + predictions[i], 0), 100)

#     if return_H:
#         return predictions, H_sim
#     else:
#         return predictions


# # %%
# rng = np.random.default_rng()

# # helper function for rejection sampling to ensure positive alpha values
# def sample_positive_normal(mean, std_dev, size):
#     samples = rng.normal(loc=mean, scale=std_dev, size=size)
#     mask = samples <= 0
#     while np.any(mask):
#         samples[mask] = rng.normal(loc=mean, scale=std_dev, size=np.sum(mask))
#         mask = samples <= 0
#     return samples


# def parameter_recovery(input, num_points=11, L=100.0, max_attempts=500):
#     print(f"Parameter recovery for: {input} (L={L})")
#     df = pd.read_csv(input)[:200]  # Load your dataset

#     CR = [np.fromstring(s.strip("[]"), sep=" ") for s in df['CR'].astype(str)]
#     EV = [np.fromstring(s.strip("[]"), sep=" ") for s in df['EV'].astype(str)]
#     PE = [np.fromstring(s.strip("[]"), sep=" ") for s in df['PE'].astype(str)]
#     H = [np.fromstring(s.strip("[]"), sep=" ") for s in df['H'].astype(str)]
#     H_first = [h[0] for h in H]

#     # Store accepted ground-truth parameters
#     CR_coefficient_true, EV_coefficient_true, PE_coefficient_true = [], [], []
#     F_factor_true, Mu_true, Beta_orth_true, Alpha_orth_true = [], [], [], []

#     # Store fitted parameters (orthogonalized)
#     CR_coefficient_fit, EV_coefficient_fit, PE_coefficient_fit = [], [], []
#     F_factor_fit, Mu_fit, Beta_orth_fit, Alpha_orth_fit = [], [], [], []

#     # Store back-transformed raw parameters for reference
#     Beta_raw_fit, Alpha_raw_fit = [], []

#     rejected_rows = 0

#     for i in range(len(df)):
#         print(f"Fitting model for row {i+1}/{len(df)}")

#         H_cleaned = H[i][~np.isnan(H[i])]
#         valid = [int(s) for s, k in enumerate(H[i]) if not np.isnan(k)]
#         h0 = H_first[i]

#         # Rejection sampling: draw parameter sets until the simulated trajectory is valid
#         found_valid = False
#         for attempt in range(max_attempts):
#             cr_c = rng.uniform(low=-0.2, high=0.2)
#             ev_c = rng.uniform(low=-0.2, high=0.2)
#             pe_c = rng.uniform(low=-0.2, high=0.2)
#             f_fac = rng.uniform(low=0, high=1)
#             beta_orth = rng.uniform(low=-20.0, high=20.0)
#             alpha_orth = rng.uniform(low=-20.0, high=20.0)
#             mu = min(max(rng.uniform(low=h0 - 5, high=h0 + 5), 5), 95)

#             H_out, H_gen = happiness_dc(
#                 cr_c, ev_c, pe_c, f_fac, mu, beta_orth, alpha_orth,
#                 CR[i], EV[i], PE[i], valid, H_cleaned.copy(),
#                 num_points=num_points, L=L, return_H=True
#             )

#             # Check stability conditions
#             if (
#                 np.all(np.isfinite(H_out))
#                 and np.max(np.abs(H_out)) <= 100
#                 and np.sum((H_gen == 0) | (H_gen == 100)) <= 2
#             ):
#                 found_valid = True
#                 break

#         if not found_valid:
#             print(f"  Skipping row {i+1}: no stable trajectory found in {max_attempts} attempts.")
#             rejected_rows += 1
#             continue

#         # Save accepted ground-truth parameters
#         CR_coefficient_true.append(cr_c)
#         EV_coefficient_true.append(ev_c)
#         PE_coefficient_true.append(pe_c)
#         F_factor_true.append(f_fac)
#         Mu_true.append(mu)
#         Beta_orth_true.append(beta_orth)
#         Alpha_orth_true.append(alpha_orth)

#         if len(CR_coefficient_true) == 1:
#             print("First accepted params:", cr_c, ev_c, pe_c, f_fac, mu, beta_orth, alpha_orth)

#         H_out += 0  # add noise
#         print(H_out)

#         # Recover results (pass a copy of H_gen so lmfit doesn't mutate it)
#         gmodel = Model(
#             happiness_dc,
#             independent_vars=['CR', 'EV', 'PE', 'Valid', 'H_cleaned', 'num_points', 'L']
#         )
#         params = gmodel.make_params(
#             CR_coefficient=0.05, EV_coefficient=0.05, PE_coefficient=0.1,
#             Mu=50, F_factor=0.5, Beta_orth=5.0, Alpha_orth=0.0
#         )
#         params['CR_coefficient'].set(min=-1, max=1)
#         params['EV_coefficient'].set(min=-1, max=1)
#         params['PE_coefficient'].set(min=-1, max=1)
#         params['Mu'].set(min=1, max=99)
#         params['F_factor'].set(min=0, max=1)
#         params['Beta_orth'].set(min=-100, max=100)
#         params['Alpha_orth'].set(min=-100, max=100)

#         result = gmodel.fit(
#             H_out, params,
#             CR=CR[i], EV=EV[i], PE=PE[i], Valid=valid,
#             H_cleaned=H_gen.copy(), num_points=num_points, L=L
#         )

#         b_orth_fit = result.params['Beta_orth'].value
#         a_orth_fit = result.params['Alpha_orth'].value

#         CR_coefficient_fit.append(result.params['CR_coefficient'].value)
#         EV_coefficient_fit.append(result.params['EV_coefficient'].value)
#         PE_coefficient_fit.append(result.params['PE_coefficient'].value)
#         Mu_fit.append(result.params['Mu'].value)
#         F_factor_fit.append(result.params['F_factor'].value)
#         Beta_orth_fit.append(b_orth_fit)
#         Alpha_orth_fit.append(a_orth_fit)

#         # Back-transform to original raw parameters
#         Beta_raw_fit.append((b_orth_fit - 3 * a_orth_fit) / L)
#         Alpha_raw_fit.append((4 * a_orth_fit) / (L ** 3))

#     print(f"Completed {len(CR_coefficient_true)}/{len(df)} rows ({rejected_rows} skipped).")
#     print("CR_coefficient correlation: ", np.corrcoef(CR_coefficient_true, CR_coefficient_fit)[0, 1])
#     print("EV_coefficient correlation: ", np.corrcoef(EV_coefficient_true, EV_coefficient_fit)[0, 1])
#     print("PE_coefficient correlation: ", np.corrcoef(PE_coefficient_true, PE_coefficient_fit)[0, 1])
#     print("Mu correlation: ", np.corrcoef(Mu_true, Mu_fit)[0, 1])
#     print("F_factor correlation: ", np.corrcoef(F_factor_true, F_factor_fit)[0, 1])
#     print("Beta_orth correlation: ", np.corrcoef(Beta_orth_true, Beta_orth_fit)[0, 1])
#     print("Alpha_orth correlation: ", np.corrcoef(Alpha_orth_true, Alpha_orth_fit)[0, 1])


# # %%
# parameter_recovery('../Outputs/Lmfit_DC_Dif.csv', L=50.0)
# parameter_recovery('../Outputs/Lmfit_Replication_DC_Dif.csv', num_points=59, L=100.0)


