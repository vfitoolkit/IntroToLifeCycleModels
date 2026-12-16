%% Life-Cycle Model 44B: Two standard endogenous states and an experienceasset (Housing and Human Capital)
% Three endogenous states: a (financial assets), house (housing), hc (human capital)
% One decision variable: p, whether to work (p=1) or not (p=0)
% One exogenous state: z (AR(1) on labor productivity units)
%
% This combines the housing of Life-Cycle Model 40 (a and house are both
% standard endogenous states, the household chooses aprime and houseprime)
% with the human capital of Life-Cycle Model 41 (hc is an experienceasset:
% hcprime(p,hc) is not chosen directly, it rises when working and
% depreciates when not working).
%
% With an experienceasset, VFI Toolkit requires that the experienceasset is
% the last of the endogenous states. Here the first two endogenous states
% are standard, and the third is the experienceasset, so
%    n_a=[n_assets,n_house,n_hc]
% and the a_grid stacks the three grids. In the toolkit this is the
% 'two standard plus one experienceasset' setup.
%
% For ReturnFn and FnsToEvaluate the first inputs are
%    (p,aprime,houseprime,a,house,hc,z,...)
% the decision variable, then the next-period values of the two STANDARD
% endogenous states, then the three current endogenous states, then z.
% There is no hcprime, because it is not chosen.
%
% Divide-and-conquer and the grid interpolation layer are applied to the
% first endogenous state, so we put assets (many grid points) first.

%% How does VFI Toolkit think about this?
%
% One decision variable: p, work (=1) or not work (=0)
% Three endogenous state variables: a, financial assets; house, housing; hc, human capital (an experienceasset)
% One stochastic exogenous state variable: z, an AR(1) process (in logs), idiosyncratic shock to labor productivity units
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=2; % Work or not work
n_a=[151,21,21]; % Endogenous asset holdings, housing, human capital
n_z=11; % Exogenous labor productivity units shock
N_j=Params.J; % Number of periods in finite horizon

%% Parameters

% Discount rate
Params.beta = 0.96;
% Preferences
Params.sigma = 2; % Coeff of relative risk aversion (curvature of utility)
Params.theta = 0.8; % share of nondurable consumption in utility (vs housing services)
Params.upsilon = 0; % CES parameter on (c,d); =0 implies unit elasticity of substitution (Cobb-Douglas)
Params.psi = 0.05; % Disutility of working

% Prices
Params.w=1; % Wage
Params.r=0.05; % Interest rate (0.05 is 5%)
Params.prent=0.07; % Rental price of housing services (per unit of housing, per period)

% Housing (as in Life-Cycle Model 40)
Params.delta_o=0.013; % Depreciation rate for owner-occupied housing
Params.phi=0.05; % Transactions cost for changing housing (fraction of current house value)
Params.gamma=0.2; % Downpayment ratio (collateral constraint: aprime>=-(1-gamma)*houseprime)

% Human capital (as in Life-Cycle Model 41)
Params.hc_accum=[0.02*ones(1,20),0.001*ones(1,N_j-20)]; % human capital accumulates 2% per-year when working for ages less than 40, then 0.1% per-year after that
Params.delta_hc=0.02; % human capital depreciates 2% per-period when not working

% Demographics
Params.agej=1:1:Params.J; % Is a vector of all the agej: 1,2,3,...,J
Params.Jr=46;

% Pensions
Params.pension=0.3;

% Exogenous shock process: AR1 on labor productivity units
Params.rho_z=0.9;
Params.sigma_epsilon_z=0.03;

% Conditional survival probabilities: sj is the probability of surviving to be age j+1, given alive at age j
% US data, taken from "National Vital Statistics Report, volume 58, number 10, March 2010."
% Conditional death probabilities (first column (qx) of Table 1, Total Population)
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
% Housing grid, from 0 to maxhouse. houseprime=0 means renter; houseprime>0 means owner.
minhouse=0;
maxhouse=5;
house_grid=minhouse+(maxhouse-minhouse)*linspace(0,1,n_a(2))'.^2; % ^2 puts more points near minhouse

% Asset grid. Includes a negative portion to allow mortgage borrowing.
% The minimum possible value of assets is -(1-gamma)*maxhouse (the maximum mortgage).
minassets=-(1-Params.gamma)*maxhouse;
maxassets=10;
n_a_neg=round(0.1*n_a(1)); % roughly 10% of points in the negative range
asset_grid_neg=linspace(minassets,0,n_a_neg)';
asset_grid_pos=maxassets*linspace(0,1,n_a(1)-n_a_neg+1)'.^3; % more points nearer 0
asset_grid=[asset_grid_neg(1:end-1); asset_grid_pos]; % both contain zero, so omit it from asset_grid_neg

% Human capital grid. Because hc is an experienceasset, hcprime will be
% interpolated onto this grid and so we need less grid points than usual
hc_grid=linspace(0.3,2,n_a(3))';

% Stacked column vector for the three endogenous states
a_grid=[asset_grid; house_grid; hc_grid];

% AR(1) process for z (labor productivity units)
[z_grid,pi_z]=discretizeAR1_FarmerToda(0,Params.rho_z,Params.sigma_epsilon_z,n_z);
z_grid=exp(z_grid); % Take exponential of the grid
[mean_z,~,~,~]=MarkovChainMoments(z_grid,pi_z); % Mean of the grid so as can normalise it
z_grid=z_grid./mean_z; % Normalise the grid on z (so that the mean of z is 1)

d_grid=[0;1]; % 0=not-working, 1=working

%% experienceasset: aprimeFn
% hcprime(p,hc), exactly as in Life-Cycle Model 41
vfoptions.experienceasset=1; % Using an experience asset (it is the last endogenous state, and the last decision variable controls it)
vfoptions.aprimeFn=@(p,hc,delta_hc,hc_accum) exp(log(hc)+hc_accum*p-delta_hc*(1-p));
% The first two inputs must be (d,a) [in the sense of aprime(d,a)], then any parameters

% We also need to tell simoptions about the experience asset
simoptions.experienceasset=1;
simoptions.aprimeFn=vfoptions.aprimeFn;
simoptions.d_grid=d_grid; % Needed to handle aprimeFn
simoptions.a_grid=a_grid; % Needed to handle aprimeFn

%% Now, create the return function
DiscountFactorParamNames={'beta','sj'};

ReturnFn=@(p,aprime,houseprime,a,house,hc,z,w,r,prent,psi,sigma,theta,upsilon,gamma,phi,delta_o,agej,Jr,pension,wg1,wg2,wg3,beta,sj) ...
    LifeCycleModel44B_ReturnFn(p,aprime,houseprime,a,house,hc,z,w,r,prent,psi,sigma,theta,upsilon,gamma,phi,delta_o,agej,Jr,pension,wg1,wg2,wg3,beta,sj);
% (p,aprime,houseprime,a,house,hc,z,...): the decision variable, the next-period
% values of the two standard endogenous states, the three current endogenous
% states, then the exogenous state z, then parameters.

%% Solve the value function
% Divide-and-conquer and the grid interpolation layer are applied (only) to
% the first endogenous state, assets.
vfoptions.divideandconquer=1; % turn on divide-and-conquer
vfoptions.gridinterplayer=1; % turn on grid interpolation layer
vfoptions.ngridinterp=20; % 20 evenly-spaced points between each pair of consecutive grid points on the first endogenous state
simoptions.gridinterplayer=vfoptions.gridinterplayer; % grid interpolation layer must also be set in simoptions (it changes Policy size/interpretation)
simoptions.ngridinterp=vfoptions.ngridinterp;

disp('Solve for Value fn and Policy fn using ValueFnIter command')
vfoptions.verbose=1; % give feedback
tic;
[V,Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,pi_z,ReturnFn,Params,DiscountFactorParamNames,[],vfoptions);
vftime=toc

% V is (a,house,hc,z,j)
size(V)
% Policy is
size(Policy)
% Policy(1,...) is p, Policy(2,...) is aprime, Policy(3,...) is houseprime.
% There is no hcprime in Policy, because it is not chosen directly. (With
% the grid interpolation layer there is also a further Policy entry that is
% related to aprime on the interpolation layer.)

%% Initial distribution of agents at birth (j=1)
% All agents are born with zero assets and zero housing (so they are renters at j=1), human capital of one, and the median z
jequaloneDist=zeros([n_a,n_z],'gpuArray');
[~,zeroassetindex]=min(abs(asset_grid));
[~,hconeindex]=min(abs(hc_grid-1));
jequaloneDist(zeroassetindex,1,hconeindex,floor((n_z+1)/2))=1;

%% Stationary distribution of households
Params.mewj=ones(1,Params.J); % Marginal distribution of households over age
for jj=2:length(Params.mewj)
    Params.mewj(jj)=Params.sj(jj-1)*Params.mewj(jj-1);
end
Params.mewj=Params.mewj./sum(Params.mewj); % Normalize to one
AgeWeightsParamNames={'mewj'};

StationaryDist=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);

%% FnsToEvaluate are how we say what we want to graph the life-cycles of
% First inputs must be (p,aprime,houseprime,a,house,hc,z), then any relevant parameters.
FnsToEvaluate.participation=@(p,aprime,houseprime,a,house,hc,z) p; % =1 if working
FnsToEvaluate.earnings=@(p,aprime,houseprime,a,house,hc,z,w) w*hc*z*p; % labor earnings
FnsToEvaluate.assets=@(p,aprime,houseprime,a,house,hc,z) a; % financial assets
FnsToEvaluate.housing=@(p,aprime,houseprime,a,house,hc,z) house; % current housing stock
FnsToEvaluate.homeownership=@(p,aprime,houseprime,a,house,hc,z) (houseprime>0); % =1 if owner next period, =0 if renter
FnsToEvaluate.humancapital=@(p,aprime,houseprime,a,house,hc,z) hc; % current human capital

%% Calculate the life-cycle profiles
AgeConditionalStats=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

%% Plot the life-cycle profiles
agevec=Params.agejshifter+(1:1:Params.J);

figure(1)
subplot(3,2,1); plot(agevec,AgeConditionalStats.participation.Mean)
title('Life Cycle Profile: Participation (p)')
subplot(3,2,2); plot(agevec,AgeConditionalStats.earnings.Mean)
title('Life Cycle Profile: Labor Earnings (w hc z p)')
subplot(3,2,3); plot(agevec,AgeConditionalStats.humancapital.Mean)
title('Life Cycle Profile: Human Capital (hc)')
subplot(3,2,4); plot(agevec,AgeConditionalStats.assets.Mean)
title('Life Cycle Profile: Financial Assets (a)')
subplot(3,2,5); plot(agevec,AgeConditionalStats.housing.Mean)
title('Life Cycle Profile: Housing (house)')
subplot(3,2,6); plot(agevec,AgeConditionalStats.homeownership.Mean)
title('Home-ownership rate (by age)')
ylim([0,1])
