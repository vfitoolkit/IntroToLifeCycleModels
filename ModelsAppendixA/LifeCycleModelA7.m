%% Life-Cycle Model A7: Three Markov (z) and three iid (e) shocks
% We now have six exogenous states, three markovs (z1, z2, z3) and three
% i.i.d. (e1,e2,e3).
%
% So the inputs to ReturnFn and FnsToEvaluate will have (...,z1,z2,z3,e1,e2,e3,...)
%
% All shocks are independent, so first we can discretize all six
% separately.
%
% We construct the grids by stacking the columns of each of the shocks, to
% get z_grid and e_grid.
%
% We do the transition matrices in stages.
% First we combine the first two shocks (in the same we did in A5i-A6)
% pi_z1z2=kron(pi_z2,pi_z1); (note reverse order)
% And then we combine this with the third shock
% pi_z=kron(pi_z3,pi_z1z2); 
% Notice that as always we use the reverse order in kron().
%
% We do the same for the i.i.d shocks
% pi_e1e2=kron(pi_e2,pi_e1);
% pi_e=kron(pi_e3,pi_e1e2);
%
% Note that we have the same sizes as before:
% size(z_grid)=sum(n_z)-by-1
% size(e_grid)=sum(n_e)-by-1
% size(pi_z)=prod(n_z)-by-prod(n_z)
% size(pi_e)=prod(n_e)-by-1
%
% With so many exogenous shocks this problem is pretty massive, so we use
% vfoptions.lowmemory=1 which uses more loops and less parallelization (so
% slower, but less memory). I also turn on vfoptions.verbose=1 so you can
% see how it is going.
%
% All of this can be done using joint-grids, or with age-dependent shocks.



%% How does VFI Toolkit think about this?
%
% One decision variable: h, labour hours worked
% One endogenous state variable: a, assets (total household savings)
% Three stochastic exogenous markov state variables: z1,z2 and z3, all are shocks to labor efficiency units
% Three stochastic exogenous i.i.d. state variables: e1,e2 and e3, all are shocks to labor efficiency units
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=51; % Endogenous labour choice (fraction of time worked)
n_a=150; % Endogenous asset holdings
n_z=[7,5,3];% Exogenous labor productivity units shock, three markov
n_e=[7,5,3]; % Exogenous labor productivity units shock, three i.i.d.
N_j=Params.J; % Number of periods in finite horizon

%% Parameters

% Discount rate
Params.beta = 0.96;
% Preferences
Params.sigma = 2; % Coeff of relative risk aversion (curvature of consumption)
Params.eta = 1.5; % Curvature of leisure (This will end up being 1/Frisch elasticity)
Params.psi = 10; % Weight on leisure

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
% Age-dependent labor productivity units
Params.kappa_j=[linspace(0.5,2,Params.Jr-15),linspace(2,1,14),zeros(1,Params.J-Params.Jr+1)];
% Exogenous shock process, z1: AR1 on labor productivity units
Params.rho_z1=0.9;
Params.sigma_epsilon_z1=0.03;
% Exogenous shock process, z2: AR1 on labor productivity units
Params.rho_z2=0.3;
Params.sigma_epsilon_z2=0.01;
% Exogenous shock process, z3: AR1 on labor productivity units
Params.rho_z3=0.1;
Params.sigma_epsilon_z3=0.05;
% Exogenous shock process, e1: i.i.d. log-normal on labor productivity units
Params.mew_e1=0;
Params.sigma_epsilon_e1=0.03;
% Exogenous shock process, e2: i.i.d. normal on labor productivity units
Params.mew_e2=1.3;
Params.sigma_epsilon_e2=0.03;
% Exogenous shock process, e3: i.i.d. uniform on labor productivity units
Params.e3_min=0.5;
Params.e3_max=1.5;

% Conditional survival probabilities: sj is the probability of surviving to be age j+1, given alive at age j
% Most countries have calculations of these (as they are used by the government departments that oversee pensions)
% In fact I will here get data on the conditional death probabilities, and then survival is just 1-death.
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
Params.wg2=3; % degree to which bequests are a luxury good (>=1; =1 would be a normal good)
Params.wg3=Params.sigma; % By using the same curvature as the utility of consumption it makes it much easier to guess appropriate parameter values for the warm glow

%% Grids
% The ^3 means that there are more points near 0 and near 10. We know from theory that the value function will be more 'curved' near zero assets,
% and putting more points near curvature (where the derivative changes the most) increases accuracy of results.
a_grid=10*(linspace(0,1,n_a).^3)'; % The ^3 means most points are near zero, which is where the derivative of the value fn changes most.

% Grid for labour choice
h_grid=linspace(0,1,n_d)'; % Notice that it is imposing the 0<=h<=1 condition implicitly
% Switch into toolkit notation
d_grid=h_grid;

%% Dealing with three wo markovs: grid and transition matrix, z_grid and pi_z
% First, just discretize each of our three AR(1) processes
% Discretize the AR(1) process z1
[z1_grid,pi_z1]=discretizeAR1_FarmerToda(0,Params.rho_z1,Params.sigma_epsilon_z1,n_z(1));
z1_grid=exp(z1_grid); % Take exponential of the grid
[mean_z1,~,~,~]=MarkovChainMoments(z1_grid,pi_z1); % Calculate the mean of the grid so as can normalise it
z1_grid=z1_grid./mean_z1; % Normalise the grid on z1 (so that the mean of z1 is exactly 1)

% Discretize the AR(1) process z2
[z2_grid,pi_z2]=discretizeAR1_FarmerToda(0,Params.rho_z2,Params.sigma_epsilon_z2,n_z(2));
z2_grid=exp(z2_grid); % Take exponential of the grid
[mean_z2,~,~,~]=MarkovChainMoments(z2_grid,pi_z2); % Calculate the mean of the grid so as can normalise it
z2_grid=z2_grid./mean_z2; % Normalise the grid on z2 (so that the mean of z2 is exactly 1)

% Discretize the AR(1) process z3
[z3_grid,pi_z3]=discretizeAR1_FarmerToda(0,Params.rho_z3,Params.sigma_epsilon_z3,n_z(3));
z3_grid=exp(z3_grid); % Take exponential of the grid
[mean_z3,~,~,~]=MarkovChainMoments(z3_grid,pi_z3); % Calculate the mean of the grid so as can normalise it
z3_grid=z3_grid./mean_z3; % Normalise the grid on z3 (so that the mean of z3 is exactly 1)

% Now, we put together the two grids, as a stacked column
z_grid=[z1_grid; z2_grid; z3_grid];

% Next, we put together pi_z
% combine the first two
pi_z1z2=kron(pi_z2,pi_z1); % note reverse order
% then combine result with the third
pi_z=kron(pi_z3,pi_z1z2); % note reverse order

%% Dealing with three i.i.d.: grid and transition matrix, e_grid and pi_e
% First, just discretize each of our three i.i.d. normal processes
% Discretize the i.i.d. log-normal e1
[e1_grid,pi_e1]=discretizeAR1_FarmerToda(Params.mew_e1,0,Params.sigma_epsilon_e1,n_e(1));
e1_grid=exp(e1_grid); % Take exponential of the grid
[mean_e1,~,~,~]=MarkovChainMoments(e1_grid,pi_e1); % Calculate the mean of the grid so as can normalise it
e1_grid=e1_grid./mean_e1; % Normalise the grid on e1 (so that the mean of e1 is exactly 1)
pi_e1=pi_e1(1,:)'; % i.i.d., so just use first row of matrix (and transpose it to column)

% Discretize the i.i.d. normal e2
[e2_grid,pi_e2]=discretizeAR1_FarmerToda(Params.mew_e2,0,Params.sigma_epsilon_e2,n_e(2));
pi_e2=pi_e2(1,:)'; % i.i.d., so just use first row of matrix (and transpose it to column)

% Discretize the i.i.d. uniform e3
e3_grid=linspace(Params.e3_min,Params.e3_max,n_e(3))';
pi_e3=ones(n_e(3),1)/n_e(3); % equal probability on each point

% Now, we put together the three grids, as a stacked column
e_grid=[e1_grid; e2_grid; e3_grid];

% Next, we put together pi_e
% combine the first two
pi_e1e2=kron(pi_e2,pi_e1); % note reverse order
% then combine result with the third
pi_e=kron(pi_e3,pi_e1e2); % note reverse order

% For i.i.d shocks, we have to tell the toolkit about them using vfoptions and simoptions
vfoptions.n_e=n_e;
vfoptions.e_grid=e_grid;
vfoptions.pi_e=pi_e;
simoptions.n_e=vfoptions.n_e;
simoptions.e_grid=vfoptions.e_grid;
simoptions.pi_e=vfoptions.pi_e;

% Use divide-and-conquer and grid interpolation layer (see Life-Cycle Models 29 and 30)
vfoptions.divideandconquer=1; % turn on divide-and-conquer
vfoptions.gridinterplayer=1; % turn on grid interpolation layer
vfoptions.ngridinterp=20; % 20 evenly-spaced points between each pair of consecutive a_grid points
simoptions.gridinterplayer=vfoptions.gridinterplayer; % grid interpolation layer must also be set in simoptions (because it changes Policy size/interpretation)
simoptions.ngridinterp=vfoptions.ngridinterp;

%% Now, create the return function
DiscountFactorParamNames={'beta','sj'};

% Use 'LifeCycleModelA7_ReturnFn', which has three markov and three i.i.d. exogenous states
ReturnFn=@(h,aprime,a,z1,z2,z3,e1,e2,e3,w,sigma,psi,eta,agej,Jr,pension,r,kappa_j,wg1,wg2,wg3,beta,sj)... 
    LifeCycleModelA7_ReturnFn(h,aprime,a,z1,z2,z3,e1,e2,e3,w,sigma,psi,eta,agej,Jr,pension,r,kappa_j,wg1,wg2,wg3,beta,sj);


%% Solve the value function iteration problem
disp('Solve for Value fn and Policy fn using ValueFnIter command')
vfoptions.lowmemory=1; % This problem is big, so use lowmemory (more loops, so slower but less memory)
vfoptions.verbose=1; % since it will be slower, get info on progress
tic;
[V, Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j, d_grid, a_grid, z_grid, pi_z, ReturnFn, Params, DiscountFactorParamNames, [], vfoptions);
toc

% V is now (a,z1,z2,z3,e1,e2,e3,j). One dimension for each state variable.
% Compare
size(V)
% with
[n_a,n_z,n_e,N_j]
% there are the same.
% Policy is
size(Policy)
% which is the same as
[length(n_d)+length(n_a)+2,n_a,n_z,n_e,N_j]
% (the +2 is two extra entries for the grid interpolation layer, see Life-Cycle Model 30)
% The n_a,n_e(1),n_e(2),N_j represent the state on which the decisions/policies
% depend, and there is one decision for each decision variable 'd' and each
% endogenous state variable 'a', one for each exogenous markov state
% variable, 'z', and one for each exogenous i.i.d state variable 'e'

%% We won't plot the Value and Policy fn, but thinking out how you would might be a good way to check you understand the form of V and Policy

%% Now, we want to graph Life-Cycle Profiles

%% Initial distribution of agents at birth (j=1)
% Before we plot the life-cycle profiles we have to define how agents are at age j=1. We will give them all zero assets.
jequaloneDist=zeros([n_a,n_z,n_e],'gpuArray'); % Put no households anywhere on grid
jequaloneDist(1,floor((n_z(1)+1)/2),floor((n_z(2)+1)/2),floor((n_z(3)+1)/2),floor((n_e(1)+1)/2),floor((n_e(2)+1)/2),floor((n_e(3)+1)/2))=1; % All agents start with zero assets, and the median shock

%% We now compute the 'stationary distribution' of households
% Start with a mass of one at initial age, use the conditional survival
% probabilities sj to calculate the mass of those who survive to next
% period, repeat. Once done for all ages, normalize to one
Params.mewj=ones(1,Params.J); % Marginal distribution of households over age
for jj=2:length(Params.mewj)
    Params.mewj(jj)=Params.sj(jj-1)*Params.mewj(jj-1);
end
Params.mewj=Params.mewj./sum(Params.mewj); % Normalize to one
AgeWeightsParamNames={'mewj'}; % So VFI Toolkit knows which parameter is the mass of agents of each age
StationaryDist=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);


%% FnsToEvaluate are how we say what we want to graph the life-cycles of
% Like with return function, we have to include (h,aprime,a,z) as first inputs, then just any relevant parameters.
FnsToEvaluate.fractiontimeworked=@(h,aprime,a,z1,z2,z3,e1,e2,e3) h; % h is fraction of time worked
FnsToEvaluate.earnings=@(h,aprime,a,z1,z2,z3,e1,e2,e3,w,kappa_j) w*kappa_j*h*z1*z2*z3*e1*e2*e3; % w*kappa_j*h*e1*e2 is the labor earnings (note: h will be zero when z is zero, so could just use w*kappa_j*h)
FnsToEvaluate.assets=@(h,aprime,a,z1,z2,z3,e1,e2,e3) a; % a is the current asset holdings
% notice that we have called these fractiontimeworked, earnings and assets

%% Calculate the life-cycle profiles
AgeConditionalStats=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

% For example
% AgeConditionalStats.earnings.Mean
% There are things other than Mean (Median, Gini, percentiles, etc.); in
% earlier deterministic models all agents were identical at each age so
% those were trivial, but now that we have an idiosyncratic shock z they
% are meaningful and worth looking at.

%% Plot the life cycle profiles of fraction-of-time-worked, earnings, and assets
figure(1)
subplot(3,1,1); plot(1:1:Params.J,AgeConditionalStats.fractiontimeworked.Mean)
title('Life Cycle Profile: Fraction Time Worked (h)')
subplot(3,1,2); plot(1:1:Params.J,AgeConditionalStats.earnings.Mean)
title('Life Cycle Profile: Labor Earnings (w kappa_j h z1 z2 z3 e1 e2 e3)')
subplot(3,1,3); plot(1:1:Params.J,AgeConditionalStats.assets.Mean)
title('Life Cycle Profile: Assets (a)')



