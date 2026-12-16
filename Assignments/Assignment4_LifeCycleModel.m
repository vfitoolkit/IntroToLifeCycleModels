%% Assignment 4: Precautionary savings and the amount of risk
% Start from Life-Cycle Model 10 (exogenous labor, an AR(1) stochastic endowment).
% Life-Cycle Model 17 compared a model with shocks to one without, and saw precautionary savings.
% Here we instead vary the amount of risk, solving the model for several values of the standard
% deviation of the innovations to the shock, sigma_epsilon_z (and once with no shocks at all), and
% compare the life-cycle profiles of assets, and aggregate assets.
%
% We keep the mean of z equal to one in every case (by normalising the grid on z), so that mean
% earnings are the same and the differences are driven by the amount of risk.
%
% The model is exactly Life-Cycle Model 10 (Assignment4_ReturnFn is just LifeCycleModel10_ReturnFn),
% the only change is that we solve it in a loop over the values of sigma_epsilon_z.

%% How does VFI Toolkit think about this?
%
% No decision variable. Can set n_d=0, d_grid=[]
% One endogenous state variable: a, assets (total household savings)
% One stochastic exogenous state variable: z, an AR(1) process (in logs), a stochastic endowment
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=0; % None
n_a=201; % Endogenous asset holdings
N_j=Params.J; % Number of periods in finite horizon
% n_z is set below, as it differs between the model with shocks and the one without

%% Parameters

% Discount rate
Params.beta = 0.96;
% Preferences
Params.sigma = 2; % Coeff of relative risk aversion (curvature of consumption)

% Prices
Params.w=1; % Wage
Params.r=0.05; % Interest rate (0.05 is 5%)

% Demographics
Params.agej=1:1:Params.J; % Is a vector of all the agej: 1,2,3,...,J
Params.Jr=46;

% Pensions
Params.pension=0.3;

% Age-dependent labor productivity units
Params.kappa_j=[linspace(0.5,2,Params.Jr-15),linspace(2,1,14),zeros(1,Params.J-Params.Jr+1)];
% Exogenous shock process: AR1 on endowment income
Params.rho_z=0.9;
% The values of the standard deviation of the innovations that we will solve for (0 means no shocks)
sigma_epsilon_z_values=[0, 0.03, 0.06, 0.09];

% Conditional survival probabilities: sj is the probability of surviving to be age j+1, given alive at age j
% Here I just use them for the US, taken from "National Vital Statistics Report, volume 58, number 10, March 2010."
% I took them from first column (qx) of Table 1 (Total Population)
% Conditional death probabilities
Params.dj=[0.006879, 0.000463, 0.000307, 0.000220, 0.000184, 0.000172, 0.000160, 0.000149, 0.000133, 0.000114, 0.000100, 0.000105, 0.000143, 0.000221, 0.000329, 0.000449, 0.000563, 0.000667, 0.000753, 0.000823,...
    0.000894, 0.000962, 0.001005, 0.001016, 0.001003, 0.000983, 0.000967, 0.000960, 0.000970, 0.000994, 0.001027, 0.001065, 0.001115, 0.001154, 0.001209, 0.001271, 0.001351, 0.001460, 0.001603, 0.001769, 0.001943, 0.002120, 0.002311, 0.002520, 0.002747, 0.002989, 0.003242, 0.003512, 0.003803, 0.004118, 0.004464, 0.004837, 0.005217, 0.005591, 0.005963, 0.006346, 0.006768, 0.007261, 0.007866, 0.008596, 0.009473, 0.010450, 0.011456, 0.012407, 0.013320, 0.014299, 0.015323,...
    0.016558, 0.018029, 0.019723, 0.021607, 0.023723, 0.026143, 0.028892, 0.031988, 0.035476, 0.039238, 0.043382, 0.047941, 0.052953, 0.058457, 0.064494,...
    0.071107, 0.078342, 0.086244, 0.094861, 0.104242, 0.114432, 0.125479, 0.137427, 0.150317, 0.164187, 0.179066, 0.194979, 0.211941, 0.229957, 0.249020, 0.269112, 0.290198, 0.312231, 1.000000];
% dj covers Ages 0 to 100
Params.sj=1-Params.dj(21:101); % Conditional survival probabilities
Params.sj(end)=0; % In the present model the last period (j=J) value of sj is actually irrelevant

% Warm glow of bequest
Params.wg1=0.3; % (relative) importance of bequests
Params.wg2=3; % degree to which bequests are a luxury good (>0; larger wg2 makes bequests more of a luxury)
Params.wg3=Params.sigma; % By using the same curvature as the utility of consumption it makes it much easier to guess appropriate parameter values for the warm glow

%% Grids
a_grid=10*(linspace(0,1,n_a).^3)'; % The ^3 means most points are near zero, which is where the derivative of the value fn changes most.
d_grid=[]; % No decision variables

%% Return function
DiscountFactorParamNames={'beta','sj'};

ReturnFn=@(aprime,a,z,w,sigma,agej,Jr,pension,r,kappa_j,wg1,wg2,wg3,beta,sj) ...
    Assignment4_ReturnFn(aprime,a,z,w,sigma,agej,Jr,pension,r,kappa_j,wg1,wg2,wg3,beta,sj);

%% Things that are the same for every amount of risk
vfoptions.divideandconquer=1; % turn on divide-and-conquer (divide-and-conquer is explained in Life-Cycle Model 29)
vfoptions.gridinterplayer=1; % turn on grid interpolation layer (grid interpolation layer is explained in Life-Cycle Model 30)
vfoptions.ngridinterp=20; % 20 evenly-spaced points between each pair of consecutive a_grid points
simoptions.gridinterplayer=vfoptions.gridinterplayer; % grid interpolation layer must also be set in simoptions (because it changes Policy size/interpretation)
simoptions.ngridinterp=vfoptions.ngridinterp;

% Mass of agents of each age
Params.mewj=ones(1,Params.J); % Marginal distribution of households over age
for jj=2:length(Params.mewj)
    Params.mewj(jj)=Params.sj(jj-1)*Params.mewj(jj-1);
end
Params.mewj=Params.mewj./sum(Params.mewj); % Normalize to one
AgeWeightsParamNames={'mewj'}; % So VFI Toolkit knows which parameter is the mass of agents of each age

% FnsToEvaluate
FnsToEvaluate.earnings=@(aprime,a,z,w,kappa_j) w*kappa_j*z; % z is the 'stochastic endowment' or 'exogenous earnings'
FnsToEvaluate.assets=@(aprime,a,z) a; % a is the current asset holdings

%% Solve the model for each amount of risk
MeanAssetsByAge=zeros(length(sigma_epsilon_z_values),N_j);
AggregateAssets=zeros(length(sigma_epsilon_z_values),1);
AggregateEarnings=zeros(length(sigma_epsilon_z_values),1);
for ii=1:length(sigma_epsilon_z_values)
    Params.sigma_epsilon_z=sigma_epsilon_z_values(ii);

    % Exogenous shocks
    if Params.sigma_epsilon_z==0
        % No shocks: z is always equal to one (its mean in all the other cases)
        n_z=1;
        z_grid=1;
        pi_z=1;
    else
        n_z=21;
        [z_grid,pi_z]=discretizeAR1_FarmerToda(0,Params.rho_z,Params.sigma_epsilon_z,n_z);
        z_grid=exp(z_grid); % Take exponential of the grid
        [mean_z,~,~,~]=MarkovChainMoments(z_grid,pi_z); % Calculate the mean of the grid so as can normalise it
        z_grid=z_grid./mean_z; % Normalise the grid on z (so that the mean of z is 1)
    end

    % Solve the value function
    [V, Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j, d_grid, a_grid, z_grid, pi_z, ReturnFn, Params, DiscountFactorParamNames, [], vfoptions);

    % Initial distribution: all start with zero assets, and the median shock
    jequaloneDist=zeros(n_a,n_z,'gpuArray');
    jequaloneDist(1,floor((n_z+1)/2))=1;
    StationaryDist=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);

    % Life-cycle profiles and aggregates
    AgeConditionalStats=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
    AggVars=EvalFnOnAgentDist_AggVars_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

    MeanAssetsByAge(ii,:)=gather(AgeConditionalStats.assets.Mean);
    AggregateAssets(ii)=gather(AggVars.assets.Mean);
    AggregateEarnings(ii)=gather(AggVars.earnings.Mean);
end

%% Compare
figure(1)
subplot(2,1,1); plot(1:1:Params.J,MeanAssetsByAge)
title('Life Cycle Profile: Mean Assets (a), by standard deviation of the shock innovations')
legend(arrayfun(@(s) sprintf('sigma_epsilon_z=%1.2f',s),sigma_epsilon_z_values,'UniformOutput',false),'Interpreter','none','Location','northwest')
xlabel('Age j')
subplot(2,1,2); plot(sigma_epsilon_z_values,AggregateAssets,'-o')
title('Aggregate Assets')
xlabel('Standard deviation of the shock innovations (sigma_epsilon_z)','Interpreter','none')

for ii=1:length(sigma_epsilon_z_values)
    fprintf('sigma_epsilon_z=%1.2f: aggregate assets %8.4f (aggregate earnings %8.4f) \n',sigma_epsilon_z_values(ii),AggregateAssets(ii),AggregateEarnings(ii))
end

% More risk means more precautionary savings: households hold more assets, both over the
% life-cycle and in aggregate. Aggregate earnings are the same in every case (up to the
% approximation of the shock process), as we normalised the mean of z to one, so the extra
% assets are driven by the risk, not by higher earnings.
