%% Life-Cycle Model 14: Model Statistics
% Now that our model has idiosyncratic shocks, households of the same age are no longer identical, and there are lots of
% model statistics worth looking at. We look at the commands VFI Toolkit has to evaluate model statistics from the agent distribution:
% 1. Aggregate variables (the mean over the whole population)
% 2. All the statistics of the whole population (mean, median, variance, gini, quantiles, etc.)
% 3. Life-cycle profiles, which are all these statistics conditional on age (and how to group ages together in bins)
% 4. Statistics conditional on a restriction (e.g., just for those households with positive assets)
% 5. Covariances and correlations between variables (in the whole population, and conditional on age)
% 6. Auto-correlations and transition probabilities, how variables are related across ages for the same household
% 7. The values of a function on the grid
%
% The model is just that of Life-Cycle Model 9 (except more points for z, n_z), and there is no change until line 161

%% How does VFI Toolkit think about this?
%
% One decision variable: h, labour hours worked
% One endogenous state variable: a, assets (total household savings)
% One stochastic exogenous state variable: z, an AR(1) process (in logs), idiosyncratic shock to labor productivity units
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=51; % Endogenous labour choice (fraction of time worked)
n_a=201; % Endogenous asset holdings
n_z=51; % Exogenous labor productivity units shock (more points than Life-Cycle Model 9, see the transition probabilities below)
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

% Warm glow of bequest
Params.wg1=0.3; % (relative) importance of bequests
Params.wg2=3; % degree to which bequests are a luxury good (>0; larger wg2 makes bequests more of a luxury)
Params.wg3=Params.sigma; % By using the same curvature as the utility of consumption it makes it much easier to guess appropriate parameter values for the warm glow

%% Grids
% The ^3 means that there are more points near 0 and near 10. We know from theory that the value function will be more 'curved' near zero assets,
% and putting more points near curvature (where the derivative changes the most) increases accuracy of results.
a_grid=10*(linspace(0,1,n_a).^3)'; % The ^3 means most points are near zero, which is where the derivative of the value fn changes most.

% First, the AR(1) process z1
if Params.rho_z<0.99
    [z_grid,pi_z]=discretizeAR1_FarmerToda(0,Params.rho_z,Params.sigma_epsilon_z,n_z);
elseif Params.rho_z>=0.99 % Rouwenhorst performs better than Farmer-Toda when the autocorrelation is very high
    [z_grid,pi_z]=discretizeAR1_Rouwenhorst(0,Params.rho_z,Params.sigma_epsilon_z,n_z);
end
z_grid=exp(z_grid); % Take exponential of the grid
[mean_z,~,~,~]=MarkovChainMoments(z_grid,pi_z); % Calculate the mean of the grid so as can normalise it
z_grid=z_grid./mean_z; % Normalise the grid on z (so that the mean of z is 1)

% Grid for labour choice
h_grid=linspace(0,1,n_d)'; % Notice that it is imposing the 0<=h<=1 condition implicitly
% Switch into toolkit notation
d_grid=h_grid;

%% Now, create the return function
DiscountFactorParamNames={'beta','sj'};

% Notice we still use 'LifeCycleModel8_ReturnFn'
ReturnFn=@(h,aprime,a,z,w,sigma,psi,eta,agej,Jr,pension,r,kappa_j,wg1,wg2,wg3,beta,sj) ...
    LifeCycleModel8_ReturnFn(h,aprime,a,z,w,sigma,psi,eta,agej,Jr,pension,r,kappa_j,wg1,wg2,wg3,beta,sj);

%% Solve the value function iteration problem
disp('Solve for Value fn and Policy fn using ValueFnIter command')
vfoptions.divideandconquer=1; % turn on divide-and-conquer (divide-and-conquer is explained in Life-Cycle Model 29)
vfoptions.gridinterplayer=1; % turn on grid interpolation layer (grid interpolation layer is explained in Life-Cycle Model 30)
vfoptions.ngridinterp=20; % 20 evenly-spaced points between each pair of consecutive a_grid points
tic;
[V, Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j, d_grid, a_grid, z_grid, pi_z, ReturnFn, Params, DiscountFactorParamNames, [], vfoptions);
toc

%% Now, we want to graph Life-Cycle Profiles

%% Initial distribution of agents at birth (j=1)
% Before we plot the life-cycle profiles we have to define how agents are at age j=1. We will give them all zero assets.
jequaloneDist=zeros(n_a,n_z,'gpuArray'); % Put no households anywhere on grid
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
simoptions.gridinterplayer=vfoptions.gridinterplayer; % grid interpolation layer must also be set in simoptions (because it changes Policy size/interpretation)
simoptions.ngridinterp=vfoptions.ngridinterp;
StationaryDist=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);

%% FnsToEvaluate are how we say what we want to graph the life-cycles of
% Like with return function, we have to include (h,aprime,a,z) as first inputs, then just any relevant parameters.
FnsToEvaluate.fractiontimeworked=@(h,aprime,a,z) h; % h is fraction of time worked
FnsToEvaluate.earnings=@(h,aprime,a,z,w,kappa_j) w*kappa_j*z*h; % w*kappa_j*z*h is the labor earnings (note: h will be zero when z is zero, so could just use w*kappa_j*h)
FnsToEvaluate.assets=@(h,aprime,a,z) a; % a is the current asset holdings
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
title('Life Cycle Profile, Mean: Fraction Time Worked (h)')
subplot(3,1,2); plot(1:1:Params.J,AgeConditionalStats.earnings.Mean)
title('Life Cycle Profile, Mean: Labor Earnings (w kappa_j z h)')
subplot(3,1,3); plot(1:1:Params.J,AgeConditionalStats.assets.Mean)
title('Life Cycle Profile, Mean: Assets (a)')

%% Unchanged from Life-Cycle Model 9 until here (except deleting some graphs)
% Except minor change to titles of the Life Cycle Profiles plotted just a
% few lines above. So that it will be clearer the difference from what we plot next.

%% 1. Aggregate variables
% The simplest model statistic is the aggregate (the mean over the whole population, all ages together)
AggVars=EvalFnOnAgentDist_AggVars_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
% Note that the inputs are the same as for LifeCycleProfiles_FHorz_Case1(), as they are for all the model statistics commands
fprintf('Aggregate (mean) earnings are %8.4f, and aggregate (mean) assets are %8.4f \n',AggVars.earnings.Mean,AggVars.assets.Mean)
% Aggregate variables are what we use most often in general equilibrium models (e.g., in an OLG model, aggregate assets is the capital stock)

%% 2. All the statistics of the whole population
% If we want more than just the mean of the whole population we use AllStats
AllStats=EvalFnOnAgentDist_AllStats_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
% You can see all the statistics by looking at, e.g.
AllStats.assets
% We see there is Mean, Median, RatioMeanToMedian, Variance, StdDeviation, LorenzCurve, Gini, Minimum, Maximum, QuantileCutoffs, QuantileMeans, and MoreInequality
fprintf('Assets: the mean is %8.4f, the median is %8.4f, and the gini coefficient is %8.4f \n',AllStats.assets.Mean,AllStats.assets.Median,AllStats.assets.Gini)
fprintf('Assets: the share of the top 10 percent is %8.4f, and the share of the bottom 50 percent is %8.4f \n',AllStats.assets.MoreInequality.Top10share,AllStats.assets.MoreInequality.Bottom50share)

% We can plot the Lorenz curves (by default the Lorenz curve has 100 points, simoptions.npoints can be used to change this)
figure(2)
plot(linspace(0,1,length(AllStats.earnings.LorenzCurve)),AllStats.earnings.LorenzCurve)
hold on
plot(linspace(0,1,length(AllStats.assets.LorenzCurve)),AllStats.assets.LorenzCurve)
plot([0,1],[0,1],'k:')
hold off
legend('Labor Earnings','Assets','45-degree line','Location','northwest')
title('Lorenz Curves (whole population)')
xlabel('Fraction of population')
ylabel('Fraction of total')
% Note: earnings are zero for all the retirees, so the Lorenz curve of earnings is flat for the bottom part of the population

% The quantiles are ventiles by default, we can change to deciles by setting
simoptions.nquantiles=10;
AllStats_deciles=EvalFnOnAgentDist_AllStats_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
% QuantileCutoffs are the values that divide the deciles (including the min and max, so there are 11), and QuantileMeans are the mean within each decile
figure(3)
bar(AllStats_deciles.assets.QuantileMeans)
title('Mean Assets in each Decile of the Asset Distribution (whole population)')
xlabel('Decile')

%% 3. Life-Cycle Profiles: all the statistics conditional on age
% We have looked already at life-cycle profiles of the age-conditional mean.
% But LifeCycleProfiles_FHorz_Case1() calculates all the same statistics as AllStats, just conditional on age.
% You can see them all be looking at, e.g.
AgeConditionalStats.earnings
% In earlier deterministic models all agents were identical at each age so the statistics other than the mean were trivial,
% but now that we have an idiosyncratic shock z they are meaningful and worth looking at.

% So for example, we could plot the life-cycle profiles of the age-conditional variance
figure(4)
subplot(3,1,1); plot(1:1:Params.J,AgeConditionalStats.fractiontimeworked.Variance)
title('Life Cycle Profile, Variance: Fraction Time Worked (h)')
subplot(3,1,2); plot(1:1:Params.J,AgeConditionalStats.earnings.Variance)
title('Life Cycle Profile, Variance: Labor Earnings (w kappa_j z h)')
subplot(3,1,3); plot(1:1:Params.J,AgeConditionalStats.assets.Variance)
title('Life Cycle Profile, Variance: Assets (a)')
xlabel('Age j')

% AgeConditionalStats was computed before we set simoptions.nquantiles=10, so it has the default 20 quantiles (ventiles).
% We recompute to get the decile means conditional on age
AgeConditionalStats_deciles=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
% And we plot the decile means (each line is one decile)
figure(5)
subplot(3,1,1); plot(1:1:Params.J,AgeConditionalStats_deciles.fractiontimeworked.QuantileMeans)
title('Life Cycle Profile, Decile Means: Fraction Time Worked (h)')
subplot(3,1,2); plot(1:1:Params.J,AgeConditionalStats_deciles.earnings.QuantileMeans)
title('Life Cycle Profile, Decile Means: Labor Earnings (w kappa_j z h)')
subplot(3,1,3); plot(1:1:Params.J,AgeConditionalStats_deciles.assets.QuantileMeans)
title('Life Cycle Profile, Decile Means: Assets (a)')
xlabel('Age j')

% We can plot the life-cycle profiles of the age-conditional Gini coefficients
figure(6)
subplot(2,1,1); plot(1:1:Params.J,AgeConditionalStats.earnings.Gini)
title('Life Cycle Profile, Gini: Labor Earnings (w kappa_j z h)')
subplot(2,1,2); plot(1:1:Params.J,AgeConditionalStats.assets.Gini)
title('Life Cycle Profile, Gini: Assets (a)')
xlabel('Age j')

% But these Gini coefficients for each single age don't tell us about
% inequality in the model economy as a whole. Let's instead look at the
% Gini for labor earnings among all working age people.

% We can set agegroupings to group ages into bins, lets first just do five year bins
simoptions.agegroupings=1:5:N_j;
AgeConditionalStats_5yrs=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

figure(7)
subplot(2,1,1); plot(1:5:Params.J,AgeConditionalStats_5yrs.earnings.Gini)
title('Life Cycle Profile, Gini: Labor Earnings (w kappa_j z h)')
subplot(2,1,2); plot(1:5:Params.J,AgeConditionalStats_5yrs.assets.Gini)
title('Life Cycle Profile, Gini: Assets (a)')
xlabel('Age j, grouped into 5 year age bins')

% We might also set a group of 'working age'
simoptions.agegroupings=[1,Params.Jr];
AgeConditionalStats_WorkingAgeRetired=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
fprintf('Gini of labor earnings among working age: %8.4f \n',AgeConditionalStats_WorkingAgeRetired.earnings.Gini(1))
fprintf('Gini of assets among working age: %8.4f, and among retirees: %8.4f \n',AgeConditionalStats_WorkingAgeRetired.assets.Gini(1),AgeConditionalStats_WorkingAgeRetired.assets.Gini(2))
% Note: The Gini coefficient of earnings of the retirees is NaN because there is no variation in the earnings (they are all zero).

% Go back to the default of every age being its own age group
simoptions=rmfield(simoptions,'agegroupings');

%% 4. Statistics conditional on a restriction
% Sometimes we want the statistics of just part of the population. For example, just those households with positive assets.
% We do this using a conditional restriction, which is a function that takes the value 1 for those we want to include, and 0 for those we do not.
% Conditional restrictions take the same inputs as FnsToEvaluate.
simoptions.conditionalrestrictions.positiveassets=@(h,aprime,a,z) (a>0);
AllStats_restricted=EvalFnOnAgentDist_AllStats_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
% The unconditional statistics are the same as before, and the statistics conditional on the restriction are in, e.g.,
AllStats_restricted.positiveassets.earnings
% We also get the mass (fraction of the population) satisfying the restriction
fprintf('Fraction of households with positive assets: %8.4f \n',AllStats_restricted.positiveassets.RestrictedSampleMass)
fprintf('Mean earnings: of all households %8.4f, of households with positive assets %8.4f \n',AllStats_restricted.earnings.Mean,AllStats_restricted.positiveassets.earnings.Mean)

% Conditional restrictions work in the same way in life-cycle profiles
AgeConditionalStats_restricted=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
figure(8)
subplot(2,1,1); plot(1:1:Params.J,AgeConditionalStats_restricted.positiveassets.RestrictedSampleMass./Params.mewj)
title('Fraction of Households with Positive Assets, by age')
subplot(2,1,2); plot(1:1:Params.J,AgeConditionalStats_restricted.earnings.Mean)
hold on
plot(1:1:Params.J,AgeConditionalStats_restricted.positiveassets.earnings.Mean)
hold off
legend('All households','Households with positive assets')
title('Life Cycle Profile, Mean: Labor Earnings (w kappa_j z h)')
xlabel('Age j')
% Note: the restricted sample mass in life-cycle profiles is the mass at each age that satisfies the restriction (as a fraction of the
% whole population), so we divide by the mass of each age (Params.mewj) to get the fraction of each age that satisfies the restriction.

% Remove the conditional restriction
simoptions=rmfield(simoptions,'conditionalrestrictions');

%% 5. Covariances and correlations between variables
% We can calculate the cross-sectional covariance and correlation between every pair of FnsToEvaluate
CrossSectionCorr=EvalFnOnAgentDist_CrossSectionCovarCorr_FHorz(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
fprintf('Correlation of labor earnings and assets (whole population): %8.4f \n',CrossSectionCorr.earnings.CorrelationWith.assets)
% They are also given as matrices (rows and columns in the same order as FnsToEvaluate)
CrossSectionCorr.CorrelationMatrix

% And we can calculate the same conditional on age
AgeConditionalCrossSectionCorr=EvalFnOnAgentDist_AgeConditionalStats_CrossSectionCovarCorr_FHorz(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
figure(9)
plot(1:1:Params.Jr-1,AgeConditionalCrossSectionCorr.earnings.CorrelationWith.assets(1:Params.Jr-1))
title('Correlation of Labor Earnings and Assets, conditional on age (working age)')
xlabel('Age j')
% Note: for the retirees earnings are all zero, so the correlation is NaN (we only plot working ages)
% Note: in the first period everyone has zero assets, so the correlation is also NaN at age j=1

%% 6. Auto-correlations and transition probabilities
% The statistics so far are all about the cross-section. We can also look at how the same household is related across ages.
% For example, the correlation between earnings this period and earnings next period.
% These are calculated from the agent distribution and the policy, without needing to simulate panel data (which we saw in Life-Cycle Model 13)
% We need to input pi_z, as the auto-correlations depend on how the exogenous shocks evolve
simoptions.transprobs={'earnings'}; % compute the transition probabilities for earnings (by default none are computed)
simoptions.transprobquantiles=5; % compute the transition probabilities between quintiles
% Note: we use more points for z (n_z=51) than in Life-Cycle Model 9 so that the earnings quintiles are close to equal in size; with few points many households have exactly the same earnings, and these ties make the quintiles unequal in size
CorrTransProbs=EvalFnOnAgentDist_AutoCorrTransProbs_FHorz(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,pi_z,simoptions);
figure(10)
plot(1:1:Params.Jr-2,CorrTransProbs.earnings.AutoCorrelation(1:Params.Jr-2))
title('Auto-correlation of Labor Earnings, between age j and age j+1 (working age)')
xlabel('Age j')
% Note: the auto-correlation between age j and j+1 is reported for j=1,...,N_j-1, and is NaN once one of the two ages is retired

% The transition probabilities between earnings quintiles, from age 40 to age 41
jj=40-Params.agejshifter; % model period for age 40
disp('Transition probabilities between earnings quintiles, from age 40 (rows) to age 41 (columns)')
CorrTransProbs.earnings.TransitionProbs(:,:,jj)
% simoptions.timehorizons can be used to get the auto-correlations between age j and j+K for other horizons K

simoptions=rmfield(simoptions,{'transprobs','transprobquantiles'});

%% 7. The values on the grid
% Sometimes we just want the values of a function at every point on the grid, so that we can do our own calculations with them
ValuesOnGrid=EvalFnOnAgentDist_ValuesOnGrid_FHorz_Case1(Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
% Note that this does not use the agent distribution, and so StationaryDist is not an input
size(ValuesOnGrid.earnings) % is [n_a,n_z,N_j]
% Combining this with the agent distribution (which is also [n_a,n_z,N_j]) we can calculate any model statistic we want ourselves.
% For example, the aggregate earnings are
AggEarnings=sum(ValuesOnGrid.earnings(:).*StationaryDist(:));
fprintf('Aggregate earnings computed from ValuesOnGrid: %8.4f, and from AggVars: %8.4f \n',AggEarnings,AggVars.earnings.Mean)
