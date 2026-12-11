%% Assignment 3: The natural borrowing limit
% Start from Life-Cycle Model 10 (exogenous labor, an AR(1) stochastic endowment).
% Until now households could not borrow at all (a zero borrowing limit, a>=0).
% Here we let households borrow, up to the 'natural borrowing limit': the most a household
% can borrow and still be certain to repay, even if it receives the worst possible shock
% every period for the rest of its life. We solve the model twice, once with a zero
% borrowing limit and once with the natural borrowing limit, and compare the life-cycle
% profiles of assets and consumption, and aggregate assets.
%
% There are three changes from Life-Cycle Model 10:
% 1. The asset grid now includes negative values (down to the natural borrowing limit).
% 2. The borrowing limit is a parameter, aprimemin, which depends on age, and the return
%    function imposes aprime>=aprimemin (see Assignment3_ReturnFn).
% 3. No warm-glow of bequests: with borrowing, households could die in debt, and the
%    warm-glow function is not defined for negative bequests. (Lenders just lose the debt of
%    households that die; we ignore this.)

%% How does VFI Toolkit think about this?
%
% No decision variable. Can set n_d=0, d_grid=[]
% One endogenous state variable: a, assets (total household savings), which can now be negative
% One stochastic exogenous state variable: z, an AR(1) process (in logs), a stochastic endowment
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=0; % None
n_a_neg=101; % Grid points for negative assets (including zero)
n_a_pos=201; % Grid points for positive assets (including zero)
n_a=n_a_neg+n_a_pos-1; % Endogenous asset holdings (zero is only counted once)
n_z=21; % Exogenous labor productivity units shock
N_j=Params.J; % Number of periods in finite horizon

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
Params.sigma_epsilon_z=0.03;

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

%% Exogenous shocks
[z_grid,pi_z]=discretizeAR1_FarmerToda(0,Params.rho_z,Params.sigma_epsilon_z,n_z);
z_grid=exp(z_grid); % Take exponential of the grid
[mean_z,~,~,~]=MarkovChainMoments(z_grid,pi_z); % Calculate the mean of the grid so as can normalise it
z_grid=z_grid./mean_z; % Normalise the grid on z (so that the mean of z is 1)

%% The natural borrowing limit
% Let B_j be the most a household can owe at the start of age j and still be certain to repay.
% The worst case is that the household receives the lowest income every period from now on,
% and consumes (almost) nothing. The lowest income at age j is
%   ymin_j = w*kappa_j*min(z) during working age, and the pension in retirement.
% In the last period, the household must not die in debt, so it can owe at most what it can repay
% this period: B_J = ymin_J/(1+r). Working backwards, B_j = (ymin_j + B_{j+1})/(1+r), with B_{J+1}=0.
B=zeros(1,N_j+1); % B(N_j+1)=0, no debt after the last period
for jj=N_j:-1:1
    ymin_j=Params.w*Params.kappa_j(jj)*min(z_grid)*(jj<Params.Jr)+Params.pension*(jj>=Params.Jr);
    B(jj)=(ymin_j+B(jj+1))/(1+Params.r);
end
% The borrowing limit applies to next period assets, so at age j the household chooses aprime>=-B_{j+1}
aprimemin_natural=-B(2:N_j+1);
aprimemin_zero=zeros(1,N_j);

%% Grids
% Negative assets down to the largest natural borrowing limit (across all ages), and positive assets up to 10.
% Both halves put most points near zero, where the value function is most curved.
amin=-max(B);
a_grid_neg=amin*flip(linspace(0,1,n_a_neg).^3)'; % from amin up to zero
a_grid_pos=10*(linspace(0,1,n_a_pos).^3)'; % from zero up to 10
a_grid=[a_grid_neg; a_grid_pos(2:end)]; % zero is the n_a_neg-th grid point
zeroassetindex=n_a_neg;

d_grid=[]; % No decision variables

%% Now, create the return function
DiscountFactorParamNames={'beta','sj'};

ReturnFn=@(aprime,a,z,w,sigma,agej,Jr,pension,r,kappa_j,aprimemin) ...
    Assignment3_ReturnFn(aprime,a,z,w,sigma,agej,Jr,pension,r,kappa_j,aprimemin);

%% Things that are the same for both borrowing limits
vfoptions.divideandconquer=1; % turn on divide-and-conquer (divide-and-conquer is explained in Life-Cycle Model 29)
vfoptions.gridinterplayer=1; % turn on grid interpolation layer (grid interpolation layer is explained in Life-Cycle Model 30)
vfoptions.ngridinterp=20; % 20 evenly-spaced points between each pair of consecutive a_grid points
simoptions.gridinterplayer=vfoptions.gridinterplayer; % grid interpolation layer must also be set in simoptions (because it changes Policy size/interpretation)
simoptions.ngridinterp=vfoptions.ngridinterp;

% Initial distribution of agents at birth (j=1): all start with zero assets, and the median shock
jequaloneDist=zeros(n_a,n_z,'gpuArray'); % Put no households anywhere on grid
jequaloneDist(zeroassetindex,floor((n_z+1)/2))=1;

% Mass of agents of each age
Params.mewj=ones(1,Params.J); % Marginal distribution of households over age
for jj=2:length(Params.mewj)
    Params.mewj(jj)=Params.sj(jj-1)*Params.mewj(jj-1);
end
Params.mewj=Params.mewj./sum(Params.mewj); % Normalize to one
AgeWeightsParamNames={'mewj'}; % So VFI Toolkit knows which parameter is the mass of agents of each age

% FnsToEvaluate
FnsToEvaluate.earnings=@(aprime,a,z,w,kappa_j) w*kappa_j*z; % z is the 'stochastic endowment' or 'exogenous earnings'
FnsToEvaluate.assets=@(aprime,a,z) a; % a is the current asset holdings (negative is debt)
FnsToEvaluate.consumption=@(aprime,a,z,agej,Jr,w,kappa_j,r,pension) (agej<Jr)*(w*kappa_j*z+(1+r)*a-aprime)+(agej>=Jr)*(pension+(1+r)*a-aprime);

%% Solve with a zero borrowing limit
Params.aprimemin=aprimemin_zero;
[V_zero, Policy_zero]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j, d_grid, a_grid, z_grid, pi_z, ReturnFn, Params, DiscountFactorParamNames, [], vfoptions);
StationaryDist_zero=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy_zero,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);
AgeConditionalStats_zero=LifeCycleProfiles_FHorz_Case1(StationaryDist_zero,Policy_zero,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
AggVars_zero=EvalFnOnAgentDist_AggVars_FHorz_Case1(StationaryDist_zero,Policy_zero,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

%% Solve with the natural borrowing limit
Params.aprimemin=aprimemin_natural;
[V_natural, Policy_natural]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j, d_grid, a_grid, z_grid, pi_z, ReturnFn, Params, DiscountFactorParamNames, [], vfoptions);
StationaryDist_natural=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy_natural,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);
AgeConditionalStats_natural=LifeCycleProfiles_FHorz_Case1(StationaryDist_natural,Policy_natural,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
AggVars_natural=EvalFnOnAgentDist_AggVars_FHorz_Case1(StationaryDist_natural,Policy_natural,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

%% Compare
figure(1)
subplot(3,1,1); plot(1:1:Params.J,aprimemin_zero,1:1:Params.J,aprimemin_natural)
title('Borrowing limit on next period assets (aprime), by age')
legend('zero borrowing limit','natural borrowing limit','Location','southeast')
subplot(3,1,2); plot(1:1:Params.J,AgeConditionalStats_zero.assets.Mean,1:1:Params.J,AgeConditionalStats_natural.assets.Mean)
title('Life Cycle Profile: Mean Assets (a)')
subplot(3,1,3); plot(1:1:Params.J,AgeConditionalStats_zero.consumption.Mean,1:1:Params.J,AgeConditionalStats_natural.consumption.Mean)
title('Life Cycle Profile: Mean Consumption (c)')
xlabel('Age j')

fprintf('Aggregate assets with a zero borrowing limit:    %8.4f \n',AggVars_zero.assets.Mean)
fprintf('Aggregate assets with the natural borrowing limit: %8.4f \n',AggVars_natural.assets.Mean)

% Earnings are low when young and rise with age, so households would like to borrow when young to
% smooth consumption. With a zero borrowing limit they cannot, so the young have zero assets and
% consumption that just tracks their earnings. With the natural borrowing limit the young borrow,
% consumption is smoother, and assets are negative early in life. Because households start out in
% debt, they also hold fewer assets later in life, and aggregate assets are lower.
% Notice that even with the natural borrowing limit households stay well away from the limit itself:
% being at the limit would mean zero consumption if they then received the worst shock every period.
