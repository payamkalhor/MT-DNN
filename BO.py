import time
import numpy as np
import torch
from typing import Optional, Dict

from botorch import fit_gpytorch_model
from botorch.acquisition.multi_objective.monte_carlo import qNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.samplers import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

# tf.compat.v1.disable_eager_execution()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Multi-output SingleTaskGP to model the two objectives with a homoskedastic Gaussian likelihood with an inferred noise level
# The models are initialized with  2( ^}^q^q+1) points drawn randomly

def generate_initial_data(problem, n):
    # generate training data
    train_x = draw_sobol_samples(bounds=problem.bounds, n=n, q=1).squeeze(1)
    train_obj = problem(train_x, iteration=0)
    return train_x, train_obj


def initialize_model(problem, train_x, train_obj):
    train_x = normalize(train_x, problem.bounds)
    train_y = train_obj
    models = []
    for i in range(train_y.shape[-1]):
        models.append(SingleTaskGP(train_x, train_y[..., i: i + 1], outcome_transform=Standardize(m=1)))
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    return mll, model


# Define a helper function that performs the essential BO step for  ^}^q^~ NEHVI (Noisy Expected Hypervolume Improvement)
# 1) initializes the  ^}^q^~ NEHVI acquisition function; 2) optimizes it; 3) returns the batch along with the observed function values


def optimize_qnehvi_and_get_observation(problem, model, train_x, train_obj, sampler, iteration):
    """Optimizes the qNEHVI acquisition function, and returns a new candidate and observation."""

    CANDIDATES = 1
    NUM_RESTARTS = 10
    RAW_SAMPLES = 512

    standard_bounds = torch.zeros(2, problem.dim, dtype=torch.double, device=DEVICE)
    standard_bounds[1] = 1

    train_x = normalize(train_x, problem.bounds)
    print('Declaring acquisition function...')
    start_acq = time.time()
    acq_func = qNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=problem.ref_point.tolist(),  # use known reference point
        X_baseline=train_x,
        sampler=sampler,
        prune_baseline=True,
        # define an objective that specifies which outcomes are the objectives
        objective=IdentityMCMultiOutputObjective(outcomes=list(range(problem.num_objectives))),
    )
    print(f'Acquisition function ready in {time.time() - start_acq} seconds')
    # optimize
    print(f'Optimizing acquisition function...')
    start_opt = time.time()
    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=standard_bounds,
        q=CANDIDATES,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,  # used for intialization heuristic
        options={"batch_limit": 5, "maxiter": 200},
        sequential=True,
    )
    print(f'Optimization run in {time.time() - start_opt} seconds')
    # observe new values
    new_x = unnormalize(candidates.detach(), bounds=problem.bounds)
    print('Quering process to get observation...')
    new_obj = problem(new_x, str(iteration))
    print('New observation collected')
    return new_x, new_obj


def run_BO(
        problem, 
        results_path : str = '',
        epochs : int = 100, 
        mc_samples : int = 1,
        time_lim : float = 9000.,
        verbose : bool = True,
        initial_data_path : Optional[str] = None) -> Dict:

    start_time = time.time()
    #   global results
    hv = Hypervolume(ref_point=problem.ref_point)
    hvs = []

    # call helper functions to generate initial training data and initialize model
    if initial_data_path is None:
        # call helper functions to generate initial training data and initialize model
        train_x, train_obj = generate_initial_data(problem, n=int(2*(problem.dim.item()+1)))
#        train_x, train_obj = generate_initial_data(problem, n=2)
    else:
        init_data = np.load(initial_data_path)
        print(f'Initialize model with {init_data.shape[0]} data points')
        train_x = torch.from_numpy(init_data[:, :problem.dim.item()])
        train_obj = torch.from_numpy(init_data[:, problem.dim.item():])

    mll, model = initialize_model(problem, train_x, train_obj)

    # compute pareto front
    if train_obj.shape[0] > 0:
        pareto_mask = is_non_dominated(train_obj)
        pareto_y = train_obj[pareto_mask]
        # compute hypervolume
        volume = hv.compute(pareto_y)
    else:
        volume = 0.0
    hvs.append(volume)
    
    print(hvs)
    results = {'data': torch.cat([train_x, train_obj], dim=-1).cpu().numpy(), 'pareto_mask': pareto_mask.cpu().numpy(), 'hvs': hvs}
    for k in ['data', 'pareto_mask']:
        np.save(results_path+'BO_results_' + k + '.npy', results[k])
    np.save(results_path+'HV.npy', np.asarray(hvs))
    # run 'epochs' rounds of BayesOpt after the initial random batch
    for iteration in range(1, epochs + 1):
        if (time.time() - start_time) / 60. > time_lim:
            print(' too_long')
            break
    
        print(f'running iteration {iteration}')
        t0 = time.time()

        # fit the models
        print('start fitting...')
        start_fit = time.time()
        fit_gpytorch_model(mll)
        print(f'finish fitting in {time.time() - start_fit} seconds')

        # define the qNEHVI acquisition modules using a QMC sampler
        sampler = SobolQMCNormalSampler(num_samples=mc_samples)


        # optimize acquisition functions and get new observations
        new_x, new_obj = optimize_qnehvi_and_get_observation(
            problem, model, train_x, train_obj, sampler, iteration,
        )


        # update training points
        train_x = torch.cat([train_x, new_x])
        train_obj = torch.cat([train_obj, new_obj])

        # update progress
        # compute pareto front
        if train_obj.shape[0] > 0:
            pareto_mask = is_non_dominated(train_obj)
            pareto_y = train_obj[pareto_mask]
            # compute feasible hypervolume
            volume = hv.compute(pareto_y)
        else:
            volume = 0.0
        hvs.append(volume)

        # reinitialize the models so they are ready for fitting on next iteration
        # Note: we find improved performance from not warm starting the model hyperparameters
        # using the hyperparameters from the previous iteration
        mll, model = initialize_model(problem, train_x, train_obj)

        t1 = time.time()
        if verbose:
            print(
                f"\nBatch {iteration:>2}: Hypervolume (qNEHVI) = "
                f"({hvs[-1]}), "
                f"time = {(t1 - t0) / 60.:>4.8f}."
                f"\nHyper parameters : {new_x.cpu().numpy()} \n",
                end="",
            )
        else:
            print(".", end="")

        results = {'data': torch.cat([train_x, train_obj], dim=-1).cpu().numpy(), 'pareto_mask': pareto_mask.cpu().numpy(), 'hvs': hvs}
        for k in ['data', 'pareto_mask']:
            np.save(results_path+'BO_results_' + k + '.npy', results[k])
        np.save(results_path+'HV.npy', np.asarray(hvs))
    return results
    
    
