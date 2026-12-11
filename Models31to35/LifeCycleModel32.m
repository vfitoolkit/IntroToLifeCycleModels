%% Life-Cycle Model 32: Portfolio-Choice with Epstein-Zin preferences
% Same as life-cycle model 31, except with Epstein-Zin preferences
% Epstein-Zin preferences separate risk aversion from the intertemporal
% elasticity of substitution, which is important for problems like this as
% the intertemporal elasticity of substitution will control the amount of
% saving for retirement, while risk aversion will determine the share of
% savings invested in the risky asset.

% Just need to add a small number of lines to specify that we want
% Epstein-Zin preferences, rest is unchanged. Note that as in Life-Cycle
% model 31 we are using 'riskyasset'.

% In terms of code, using 'riskyasset' means:
% The return function and functions to evaluate have first inputs (d,a,z,...) [no aprime like in Case1]
% We need to define aprime(d,u), which is done around line 140
% When doing value function iteration, agent distribution, etc., we need to use the Case3 instead of Case1 commands.

% Because EZ is in utility-units, we can just keep using the same return
% function. EZ in utility-units then adds additional risk aversion using parameter phi.

% There is not much agreement on how to handle mortality risk with Epstein-Zin preferences
% We can treat them as a risk
vfoptions.survivalprobability='sj';
DiscountFactorParamNames={'beta'};
% Or we could just treat them as another discount factor
% DiscountFactorParamNames={'beta','sj'};


%% How does VFI Toolkit think about this?
%
% Two decision variable: riskyshare and savings (total savings, and the share of savings invested in the risky asset)
% One endogenous state variable: a, assets
% One stochastic exogenous state variable: z, an AR(1) process (in logs), idiosyncratic shock to labor productivity units
% One between-period i.i.d. variable: u, the return to the risky asset
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=[51,301]; % Decisions: riskyshare, savings
n_a=301; % Endogenous asset holdings
n_z=21; % Exogenous labor productivity units shock
n_u=5; % Between period i.i.d. shock
N_j=Params.J; % Number of periods in finite horizon

vfoptions.riskyasset=1; % riskyasset aprime(d,u)
simoptions.riskyasset=1;

% Specify Epstein-Zin preferences
vfoptions.exoticpreferences='EpsteinZin';
vfoptions.EZpositiveutility=0; % Epstein-Zin preferences in utility-units have to be handled differently depending on whether the utility function is positive or negative valued (this is all done internally, you just need to use vfoptions to specify which)
vfoptions.EZriskaversion='phi'; % additional risk-aversion
% Params.phi is set below

%% To speed up the use of riskyasset we use 'refine_d', which requires us to set the decision variables in a specific order
vfoptions.refine_d=[0,1,1]; % tell the code how many d1, d2, and d3 there are
% Idea is to distinguish three categories of decision variable:
%  d1: decision is in the ReturnFn but not in aprimeFn
%  d2: decision is in the aprimeFn but not in ReturnFn
%  d3: decision is in both ReturnFn and in aprimeFn
% Note: ReturnFn must use inputs (d1,d3,..) 
%       aprimeFn must use inputs (d2,d3,..)
% n_d must be set up as n_d=[n_d1, n_d2, n_d3]
% d_grid must be set up as d_grid=[d1_grid; d2_grid; d3_grid];
% It is possible to solve models without any d1, as is the case here.
simoptions.refine_d=vfoptions.refine_d;


%% Parameters

% Discount rate
Params.beta = 0.96;
% Preferences
Params.sigma=10; % Coeff of relative risk aversion (curvature of consumption)
Params.phi=10; % Additional risk aversion (from Epstein-Zin preferences)

% Prices
Params.w=1; % Wage

% Asset returns
Params.r=0.05; % Rate of return on risk free asset
% u is the stochastic component of the excess returns to the risky asset
Params.rp=0.03; % Mean excess returns to the risky asset (so the mean return of the risky asset will be r+rp)
Params.sigma_u=0.025; % Standard deviation of innovations to the risky asset
Params.rho_u=0; % Asset return risk component is modeled as iid (if you regress, e.g., the percent change in S&P500 on its one year lag you get a coefficient of essentially zero)
[u_grid, pi_u]=discretizeAR1_FarmerToda(Params.rp,Params.rho_u,Params.sigma_u,n_u);
pi_u=pi_u(1,:)'; % This is iid

% Demographics
Params.agej=1:1:Params.J; % Is a vector of all the agej: 1,2,3,...,J
Params.Jr=46;

% Pensions
Params.pension=0.3;

% Age-dependent labor productivity units
Params.kappa_j=[linspace(0.5,2,Params.Jr-15),linspace(2,1,14),zeros(1,Params.J-Params.Jr+1)];
% Exogenous shock process: AR1 on labor productivity units
Params.rho_z=0.9;
Params.sigma_epsilon_z=0.03;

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

%% Grids
% The ^3 means that there are more points near 0 and near 10. We know from theory that the value function will be more 'curved' near zero assets,
% and putting more points near curvature (where the derivative changes the most) increases accuracy of results.
a_grid=40*(linspace(0,1,n_a).^3)'; % The ^3 means most points are near zero, which is where the derivative of the value fn changes most.

% First, the AR(1) process z
[z_grid,pi_z]=discretizeAR1_FarmerToda(0,Params.rho_z,Params.sigma_epsilon_z,n_z);
z_grid=exp(z_grid); % Take exponential of the grid
[mean_z,~,~,~]=MarkovChainMoments(z_grid,pi_z); % Calculate the mean of the grid so as can normalise it
z_grid=z_grid./mean_z; % Normalise the grid on z (so that the mean of z is exactly 1)

% Share of assets invested in the risky asset
riskyshare_grid=linspace(0,1,n_d(1))'; % Share of assets, from 0 to 1
% Set up d for VFI Toolkit (is the two decision variables)
d_grid=[riskyshare_grid; a_grid]; % Note: this does not have to be a_grid, I just chose to use same grid for savings as for assets

%% Define aprime function used for Case 3 (value of next period assets, determined by this period decision, and u shock)

% riskyasset: aprime_val=aprimeFn(d,u)
% vfoptions.refine_d: the decision variables input to aprimeFn are d2,d3
aprimeFn=@(riskyshare,savings,u, r) LifeCycleModel31_aprimeFn(riskyshare,savings, u, r); % Will return the value of aprime
% Note that u is risky asset excess return and effectively includes both the (excess) mean and standard deviation of risky assets

%% Put the risky asset into vfoptions and simoptions
vfoptions.aprimeFn=aprimeFn;
vfoptions.n_u=n_u;
vfoptions.u_grid=u_grid;
vfoptions.pi_u=pi_u;
simoptions.aprimeFn=aprimeFn;
simoptions.n_u=n_u;
simoptions.u_grid=u_grid;
simoptions.pi_u=pi_u;
% Because a_grid and d_grid are involved in risky assets, but are not
% normally needed for agent distribution simulation, we have to also
% include these in simoptions
simoptions.a_grid=a_grid;
simoptions.d_grid=d_grid;

%% Now, create the return function
% DiscountFactorParamNames={'beta','sj'};

% Use 'LifeCycleModel31_ReturnFn' (because we want to turn off the bequests for now)
ReturnFn=@(savings,a,z,w,sigma,agej,Jr,pension,kappa_j) ...
    LifeCycleModel31_ReturnFn(savings,a,z,w,sigma,agej,Jr,pension,kappa_j);
% vfoptions.refine_d: only (d1,d3,..) are input to ReturnFn [this model has no d1, so here just d3]

%% Solve the value function iteration problem
disp('Solve for Value fn and Policy fn using ValueFnIter command')
% divide-and-conquer and grid interpolation layer cannot be applied to non-standard endogenous states, such as riskyasset
tic;
[V, Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j,d_grid, a_grid, z_grid, pi_z, ReturnFn, Params, DiscountFactorParamNames, [], vfoptions);
toc

% V is now (a,z,j). This was already true, just that previously z was trivial (a single point) 
% Compare
size(V)
% with
[n_a,n_z,N_j]
% there are the same.
% Policy is
size(Policy)
% which is the same as
[length(n_d),n_a,n_z,N_j]
% The n_a,n_z,N_j represent the state on which the decisions/policies
% depend, and there is one decision for each decision variable 'd'


%% Let's take a quick look at what we have calculated, namely V and Policy

% The value function V depends on the state, so now it depends on both asset holdings and age.

% We can plot V as a 3d plot (surf is matlab command for 3d plot)
% Which z value should we plot? I will plot the median
zind=floor((n_z+1)/2); % This will be the median
figure(1)
subplot(2,1,1); surf(a_grid*ones(1,Params.J),ones(n_a,1)*(1:1:Params.J),reshape(V(:,zind,:),[n_a,Params.J]))
title('Value function: median value of z')
xlabel('Age j')
ylabel('Assets (a)')
subplot(2,1,2); surf(a_grid*ones(1,Params.J),ones(n_a,1)*(Params.agejshifter+(1:1:Params.J)),reshape(V(:,zind,:),[n_a,Params.J]))
title('Value function: median value of z')
xlabel('Age in Years')
ylabel('Assets (a)')

% Do another plot of V, this time as a function (of assets) for a given age (I do a few for different ages)
figure(2)
subplot(5,1,1); plot(a_grid,V(:,1,1),a_grid,V(:,zind,1),a_grid,V(:,end,1)) % j=1
title('Value fn at age j=1')
legend('min z','median z','max z') % Just include the legend once in the top subplot
subplot(5,1,2); plot(a_grid,V(:,1,20),a_grid,V(:,zind,20),a_grid,V(:,end,20)) % j=20
title('Value fn at age j=20')
subplot(5,1,3); plot(a_grid,V(:,1,45),a_grid,V(:,zind,45),a_grid,V(:,end,45)) % j=45
title('Value fn at age j=45')
subplot(5,1,4); plot(a_grid,V(:,1,Params.Jr),a_grid,V(:,zind,Params.Jr),a_grid,V(:,end,Params.Jr)) % j=Jr
title(sprintf('Value fn at age j=%i (first year of retirement)',Params.Jr))
subplot(5,1,5); plot(a_grid,V(:,1,81),a_grid,V(:,zind,81),a_grid,V(:,end,81)) % j=81
title('Value fn at age j=81')
xlabel('Assets (a)')

% Convert the policy function to values (rather than indexes).
% Plot both as a 3d plot, again I arbitrarily choose the median value of z
figure(3)
PolicyVals=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions);
subplot(2,1,1); surf(a_grid*ones(1,Params.J),ones(n_a,1)*(1:1:Params.J),reshape(PolicyVals(2,:,zind,:),[n_a,Params.J]))
title('Policy function: savings, median z')
xlabel('Age j')
ylabel('Assets (a)')
zlabel('Savings')
subplot(2,1,2); surf(a_grid*ones(1,Params.J),ones(n_a,1)*(1:1:Params.J),reshape(PolicyVals(1,:,zind,:),[n_a,Params.J]))
title('Policy function: riskyshare, median z')
xlabel('Age j')
ylabel('Assets (a)')
zlabel('share of savings invested in risky assets (riskyshare)')

% Again, plot both policies (savings and riskyshare), this time as a function (of assets) for a given age  (I do a few for different ages)
figure(4)
subplot(5,2,1); plot(a_grid,PolicyVals(2,:,1,1),a_grid,PolicyVals(2,:,zind,1),a_grid,PolicyVals(2,:,end,1)) % j=1
title('Policy for savings at age j=1')
subplot(5,2,3); plot(a_grid,PolicyVals(2,:,1,20),a_grid,PolicyVals(2,:,zind,20),a_grid,PolicyVals(2,:,end,20)) % j=20
title('Policy for savings at age j=20')
subplot(5,2,5); plot(a_grid,PolicyVals(2,:,1,45),a_grid,PolicyVals(2,:,zind,45),a_grid,PolicyVals(2,:,end,45)) % j=45
title('Policy for savings at age j=45')
subplot(5,2,7); plot(a_grid,PolicyVals(2,:,1,Params.Jr),a_grid,PolicyVals(2,:,zind,Params.Jr),a_grid,PolicyVals(2,:,end,Params.Jr)) % j=Jr
title(sprintf('Policy for savings at age j=%i (first year of retirement)',Params.Jr))
subplot(5,2,9); plot(a_grid,PolicyVals(2,:,1,81),a_grid,PolicyVals(2,:,zind,81),a_grid,PolicyVals(2,:,end,81)) % j=81
title('Policy for savings at age j=81')
xlabel('Assets (a)')
subplot(5,2,2); plot(a_grid,PolicyVals(1,:,1,1),a_grid,PolicyVals(1,:,zind,1),a_grid,PolicyVals(1,:,end,1)) % j=1
title('Policy for riskyshare at age j=1')
legend('min z','median z','max z') % Just include the legend once in the top-right subplot
subplot(5,2,4); plot(a_grid,PolicyVals(1,:,1,20),a_grid,PolicyVals(1,:,zind,20),a_grid,PolicyVals(1,:,end,20)) % j=20
title('Policy for riskyshare at age j=20')
subplot(5,2,6); plot(a_grid,PolicyVals(1,:,1,45),a_grid,PolicyVals(1,:,zind,45),a_grid,PolicyVals(1,:,end,45)) % j=45
title('Policy for riskyshare at age j=45')
subplot(5,2,8); plot(a_grid,PolicyVals(1,:,1,Params.Jr),a_grid,PolicyVals(1,:,zind,Params.Jr),a_grid,PolicyVals(1,:,end,Params.Jr)) % j=Jr
title(sprintf('Policy for riskyshare at age j=%i (first year of retirement)',Params.Jr))
subplot(5,2,10); plot(a_grid,PolicyVals(1,:,1,81),a_grid,PolicyVals(1,:,zind,81),a_grid,PolicyVals(1,:,end,81)) % j=81
title('Policy for riskyshare at age j=81')
xlabel('Assets (a)')

%% Now, we want to graph Life-Cycle Profiles

%% Initial distribution of agents at birth (j=1)
% Before we plot the life-cycle profiles we have to define how agents are at age j=1. We will give them all zero assets.
jequaloneDist=zeros([n_a,n_z],'gpuArray'); % Put no households anywhere on grid
jequaloneDist(1,floor((n_z+1)/2))=1; % All agents start with zero assets, and the median shock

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
fprintf('Asset grid check: mass on the top grid point is %1.2e, mass in the top 10%% of the grid is %1.2e (both should be tiny, else the asset grid is binding) \n',gather(sum(StationaryDist(end,:,:),'all')),gather(sum(StationaryDist(a_grid>0.9*max(a_grid),:,:),'all')))
% riskyasset requires the grids when simulating the agent distribution to be able to handle aprime(d,u). The grids are passed in simoptions.


%% FnsToEvaluate are how we say what we want to graph the life-cycles of
% Like with return function, we have to include (savings,riskyshare,a,z) as first inputs, then just any relevant parameters.
FnsToEvaluate.riskyshare=@(riskyshare,savings,a,z) riskyshare; % riskyshare, is the fraction of savings invested in the risky asset
FnsToEvaluate.earnings=@(riskyshare,savings,a,z,w,kappa_j) w*kappa_j*z; % labor earnings
FnsToEvaluate.assets=@(riskyshare,savings,a,z) a; % a is the current asset holdings
% notice that we have called these riskyshare, earnings and assets

%% Calculate the life-cycle profiles
AgeConditionalStats=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

% For example
% AgeConditionalStats.earnings.Mean
% There are things other than Mean (Median, Gini, percentiles, etc.); in
% earlier deterministic models all agents were identical at each age so
% those were trivial, but now that we have an idiosyncratic shock z they
% are meaningful and worth looking at.

%% Plot the life cycle profiles of riskyshare, earnings, and assets
figure(5)
subplot(3,1,1); plot(1:1:Params.J,AgeConditionalStats.riskyshare.Mean)
title('Life Cycle Profile: Share of savings invested in risky asset (riskyshare)')
subplot(3,1,2); plot(1:1:Params.J,AgeConditionalStats.earnings.Mean)
title('Life Cycle Profile: Labor Earnings (w kappa_j z)')
subplot(3,1,3); plot(1:1:Params.J,AgeConditionalStats.assets.Mean)
title('Life Cycle Profile: Assets (a)')
