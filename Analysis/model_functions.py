import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
import math
import pandas as pd
from scipy.integrate import odeint
import seaborn as sns
import matplotlib.pyplot as plt
import sys
from pathlib import Path

models_dir = (Path.cwd().parent / "Models").resolve()
if str(models_dir) not in sys.path:
    sys.path.insert(0, str(models_dir))

from sindy_rl_functions_ema import *
from scipy import stats as stat
from matplotlib.pylab import LinAlgError
# print(np.__version__)

# when return_H is True, the function is treated as a generative model
def happiness_dc(CR_coefficient, EV_coefficient, PE_coefficient, F_factor, Mu, Beta, Alpha, CR, EV, PE, Valid, H_cleaned, num_points=11, return_H=False, noise=0.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()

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
            # update Happiness if using a generative model
            H_cleaned[i+1] = min(max(H_cleaned[i] + predictions[i], 0), 100)
            # predictions[i] = H_cleaned[i+1] - H_cleaned[i]
    if return_H:
        return predictions, H_cleaned
    else:
        return predictions

# when return_H is True, the function is treated as a generative model
def happiness_dc_nd(CR_coefficient, EV_coefficient, PE_coefficient, F_factor, Mu, Beta, Alpha, CR, EV, PE, Valid, H_cleaned, num_points=11, return_H=False, noise=0.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
        
    num_points = int(num_points)
    predictions = np.zeros(num_points)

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
            predictions[i] = Mu - ((Mu - H_cleaned[i]) * np.exp(-1*Beta))/np.sqrt(1+(Alpha/Beta)*np.power(Mu-H_cleaned[i],2)*(1-np.exp(-2*Beta))) + (CR_sum * CR_coefficient + EV_sum * EV_coefficient + PE_sum * PE_coefficient) + rng.normal(0, noise)
        else:
            predictions[i] = Mu - ((Mu - H_cleaned[i]) * np.exp(-1*Beta))/np.sqrt(1+(Alpha/Beta)*np.power(Mu-H_cleaned[i],2)*(1-np.exp(-2*Beta))) + (CR_sum * CR_coefficient + EV_sum * EV_coefficient + PE_sum * PE_coefficient)

        if return_H:
            # update Happiness if using a generative model
            H_cleaned[i+1] = min(max(predictions[i], 0), 100)
    if return_H:
        return predictions, H_cleaned
    else:
        return predictions

def run_SINDY(lambdas, epsilons, extensive_forget=False):
    #load data
    data = pd.read_csv('../Data/GBE_Data_SINDy.csv')

    if extensive_forget:
        data = data[['participant', 'happiness rating', 'certain reward', 'expected value', 'prediction error', 'CR4', 'CR6', 'CR8', 'EV4', 'EV6', 'EV8', 'PE4', 'PE6', 'PE8', 'dCR3', 'dCR4', 'dCR5', 'dCR6', 'dCR7', 'dCR8', 'dCR9', 'dEV3', 'dEV4', 'dEV5', 'dEV6', 'dEV7', 'dEV8', 'dEV9', 'dPE3', 'dPE4', 'dPE5', 'dPE6', 'dPE7', 'dPE8', 'dPE9', 'LA', 'CA']]
    else:
        data = data[['participant', 'happiness rating', 'certain reward', 'expected value', 'prediction error', 'CR4', 'CR6', 'CR8', 'EV4', 'EV6', 'EV8', 'PE4', 'PE6', 'PE8', 'dCR4', 'dCR6', 'dCR8', 'dEV4', 'dEV6', 'dEV8', 'dPE4', 'dPE6', 'dPE8', 'LA', 'CA']]

    for l in lambdas:
        for e in epsilons:
            print("Lambda: ", l, " Epsilon: ", e)

            folds = 1

            collect = ['CR', 'EV', 'PE', 'LA', 'CA']

            occurences = [0 for i in collect]
            
            output = {'CR':[], 'EV':[], 'PE':[], 'LA':[], 'CA':[], 'R^2':[]}

            myvar = ['happiness rating']

            if extensive_forget:
                controlvars = ['dCR3', 'dCR4', 'dCR5', 'dCR6', 'dCR7', 'dCR8', 'dCR9', 'dEV3', 'dEV4', 'dEV5', 'dEV6', 'dEV7', 'dEV8', 'dEV9', 'dPE3', 'dPE4', 'dPE5', 'dPE6', 'dPE7', 'dPE8', 'dPE9', 'LA', 'CA']
            else:
                controlvars = ['dCR4', 'dCR6', 'dCR8', 'dEV4', 'dEV6', 'dEV8', 'dPE4', 'dPE6', 'dPE8', 'LA', 'CA']
                    
            qvalslist = []
            control_inputs_training = []
            participants= []

            data.dropna(subset=['happiness rating'], inplace=True)
            list_df = []

            # fit each participant
            for i in range (1, 50000):
                df1 = data[data['participant'] == i]
                if len(df1) > 0:
                        list_df.append(df1)
                        participants.append(i)
            for df in list_df:
                control_inputs_training.append(np.array(df[controlvars])[0:])
                qvalslist.append(np.array(df[myvar])[0:])

            generalized_library, feat_names = SINDYlibrary(myvar, controlvars)
            print(feat_names)
            repeats = []
            exceptionlist = []
            coefficient_totals=[[] for i in collect]


            for i in range (0,len(list_df)):

                    newQ = []
                    newC = []
                    newQ.append(qvalslist[i])
                    newC.append(control_inputs_training[i])

                    test = [i for i, x in enumerate(newQ)]
                    np.random.seed(100)
                    np.random.shuffle(test)

                    holdoutsize = 0

                    # if fitting population model, use k-fold cross validation
                    for kfold in range(0, folds):
                        leaveout = [] 
                        try:
                            model, r2, coefficients = testSINDy(newQ, newC,
                                            generalized_library, feat_names, leaveout=leaveout, testing=True, runs=1, errperc=e, alpha=l, collect=collect)
                            output['R^2'].append(r2)
                            totals = coefficients[0]
                            values = coefficients[1]
                            for i in range(0, len(totals)):
                                if(totals[i] == True):
                                    occurences[i] += 1
                            for i in range(0, len(values)):
                                coefficient_totals[i].append(values[i])

                        except LinAlgError:
                            exceptionlist.append(i)
                            continue
                        
            print("Number of participants: ", len(output['R^2']))
            print("CR terms: ", occurences[0])  
            output['CR'] = coefficient_totals[0]
            print("EV terms: ",occurences[1])
            output['EV'] = coefficient_totals[1]
            print("PE terms: ",occurences[2]) 
            output['PE'] = coefficient_totals[2]
            print("LA terms: ",occurences[3]) 
            output['LA'] = coefficient_totals[3]
            print("CA terms: ",occurences[4]) 
            output['CA'] = coefficient_totals[4]
            DC = pd.DataFrame(output)

            print('Mean R^2', np.mean(DC['R^2']))
            print('SD R^2', np.std(DC['R^2']))
            print('Median R^2',np.median(DC['R^2']))

            # generate bar chart

            hp100 = []
            hp100.append([i *100 for i in DC['CR']])
            hp100.append([i *100 for i in DC['EV']])
            hp100.append([i *100 for i in DC['PE']])
            hp100.append([i *100 for i in DC['LA']])
            hp100.append([i *100 for i in DC['CA']])

            CR = np.mean(hp100[0])
            EV = np.mean(hp100[1])
            PE = np.mean(hp100[2])
            LA = np.mean(hp100[3])
            CA = np.mean(hp100[4])

            # print parameter statistics
            print('Means (CR, EV, PE, LA, CA): ', CR, EV, PE, LA, CA)
            print('Standard Deviations (CR, EV, PE, LA, CA): ', np.std(hp100[0]), np.std(hp100[1]), np.std(hp100[2]), np.std(hp100[3]), np.std(hp100[4]))
            print('Percent Included (CR, EV, PE, LA, CA): ', occurences[0]/len(DC), occurences[1]/len(DC), occurences[2]/len(DC), occurences[3]/len(DC), occurences[4]/len(DC)) # (12714/14039, 12850/14039, 13319/14039, 10380/14039, 9947/14039)
            print('LA > 0: ',stat.ttest_1samp(hp100[3], 0))
            print('CA > 0: ',stat.ttest_1samp(hp100[4], 0))


def compute_vif(input='../Outputs/Lmfit_DC_Dif.csv', use_cubic=True, VIF_CAP=100):
    df = pd.read_csv(input)  # Load your dataset
    vif_rows = []

    CR = [np.fromstring(s.strip("[]"), sep=" ") for s in df['CR'].astype(str)]  # Convert string representation of lists to actual lists
    EV = [np.fromstring(s.strip("[]"), sep=" ") for s in df['EV'].astype(str)]  # Convert string representation of lists to actual lists
    PE = [np.fromstring(s.strip("[]"), sep=" ") for s in df['PE'].astype(str)]  # Convert string representation of lists to actual lists
    H = [np.fromstring(s.strip("[]"), sep=" ") for s in df['H'].astype(str)]  # Convert string representation of lists to actual lists
    gammas = df['Forgetting Factor']
    baselines = df['Baseline']


    for i in range(len(CR)):
        CR_i = [0.0 for _ in range(len(CR[i]))]
        EV_i = [0.0 for _ in range(len(EV[i]))]
        PE_i = [0.0 for _ in range(len(PE[i]))]
        linear_distance_i = [0.0 for _ in range(len(CR[i]))]
        cubic_distance_i = [0.0 for _ in range(len(CR[i]))]
        for j in range(len(CR[i])):
            for k in range(j+1):
                CR_i[j]+=(CR[i][k] * gammas[i]**(j-k))
                EV_i[j]+=(EV[i][k] * gammas[i]**(j-k))
                PE_i[j]+=(PE[i][k] * gammas[i]**(j-k))
            linear_distance_i[j] = H[i][j] - baselines[i]
            cubic_distance_i[j] = (H[i][j] - baselines[i])**3
            
        df_i = pd.DataFrame({
            'Weighted_CR': CR_i,
            'Weighted_EV': EV_i,
            'Weighted_PE': PE_i,
            'Linear_Distance': linear_distance_i,
            'Constant': [1.0 for _ in range(len(CR[i]))]
        })

        if use_cubic:
            df_i['Cubic_Distance'] = cubic_distance_i

        df_i = df_i.dropna()

        X = df_i.values  
        vifs = {
            col: variance_inflation_factor(X, idx)
            for idx, col in enumerate(df_i.columns)
            if col != 'Constant'           
        }
        vifs['Participant'] = i
        vif_rows.append(vifs)

    vif_df = pd.DataFrame(vif_rows).set_index('Participant')
    n_clipped = (vif_df > VIF_CAP).sum()          # count before clipping (inf > cap is True)
    vif_df = vif_df.clip(upper=VIF_CAP)           # inf and any value above the cap -> VIF_CAP

    vif_summary = pd.DataFrame({
        'Mean_VIF': vif_df.mean(),
        'Median_VIF': vif_df.median(),
        'SD_VIF': vif_df.std(),
        'N_valid': vif_df.count(),
        'N_clipped': n_clipped,
    })
    print(f"VIF Analysis for: {input} (Using Cubic={use_cubic})")
    print(vif_summary)