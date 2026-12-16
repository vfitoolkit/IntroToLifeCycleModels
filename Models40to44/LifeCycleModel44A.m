%% Life-Cycle Model 44A: Three standard endogenous states (Housing and Retirement)
% Three endogenous states: a (financial assets), house (housing), retired (=1 if retired, =0 if working)
% Two exogenous states: zprod (AR(1) on labor productivity units), health (three-state markov: good, fair, poor)
%
% This adds a retirement decision to Life-Cycle Model 40. In every model so
% far retirement happened at a fixed age, Jr. Now the household chooses when
% to retire: from age 60 onwards they can retire, and they must have retired
% by age 70. Retirement is absorbing (you cannot un-retire). When working the
% household gets earnings, but suffers a disutility of working, and this
% disutility depends on their health. Health is a three-state markov process
% (good, fair, poor) and it tends to get worse with age. Poor health also
% lowers labor productivity, and so earnings. So health is what drives
% different households to retire at different ages.
%
% The decision to retire is made one period ahead: choosing retiredprime=1
% today means you are retired next period. This is just like choosing
% aprime or houseprime, so 'retired' is a third standard endogenous state,
% with only two grid points, 0 and 1. Anything that is 'chosen today and is
% a state tomorrow' can be set up as a standard endogenous state, even when
% it can only take two values.
%
% Three standard endogenous states are set up just like two:
%    n_a=[n_assets,n_house,2]
%    a_grid=[asset_grid; house_grid; retired_grid] % stacked column vector
% and the ReturnFn and FnsToEvaluate take
%    (aprime,houseprime,retiredprime,a,house,retired,zprod,health,...)
% the three next-period values, then the three current values, then the
% exogenous states.
%
% Two exogenous markov states are set up as in Life-Cycle Model 27, with
% n_z=[n_zprod,n_health]. Because health tends to worsen with age, its
% transition matrix depends on age, so we give pi_z as an age-dependent
% transition matrix (as in Life-Cycle Model A4).
%
% We use divide-and-conquer and the grid interpolation layer. With three
% standard endogenous states, just as with two, they are applied to the
% first endogenous state only, so we put assets (which needs many grid
% points) first, and housing and retired (which need few) second and third.

%% How does VFI Toolkit think about this?
%
% No decision variable. Can set n_d=0, d_grid=[]
% Three endogenous state variables: a, financial assets; house, housing; retired, whether retired
% Two stochastic exogenous state variables: zprod, an AR(1) process (in logs), idiosyncratic shock to labor productivity units; health, a three-state markov
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=0; % No decision variables
n_a=[151,9,2]; % Endogenous asset holdings, housing, retired
n_zprod=7; % Exogenous labor productivity units shock
n_health=3; % Health
n_z=[n_zprod,n_health]; % The exogenous states are z=(zprod,health)
N_j=Params.J; % Number of periods in finite horizon

%% Parameters

% Discount rate
Params.beta = 0.96;
% Preferences
Params.sigma = 2; % Coeff of relative risk aversion (curvature of utility)
Params.theta = 0.8; % share of nondurable consumption in utility (vs housing services)
Params.upsilon = 0; % CES parameter on (c,d); =0 implies unit elasticity of substitution (Cobb-Douglas)
% Disutility of working, depends on health
% (These need to be big enough to matter: retiring at 60 cuts income from about 1.5 to the pension of 0.3, which costs roughly one util per period)
Params.psi_good=0.05;
Params.psi_fair=0.4;
Params.psi_poor=1.2;

% Prices
Params.w=1; % Wage
Params.r=0.05; % Interest rate (0.05 is 5%)
Params.prent=0.07; % Rental price of housing services (per unit of housing, per period)

% Housing (as in Life-Cycle Model 40)
Params.delta_o=0.013; % Depreciation rate for owner-occupied housing
Params.phi=0.05; % Transactions cost for changing housing (fraction of current house value)
Params.gamma=0.2; % Downpayment ratio (collateral constraint: aprime>=-(1-gamma)*houseprime)

% Demographics
Params.agej=1:1:Params.J; % Is a vector of all the agej: 1,2,3,...,J
% Retirement: can retire from age 60, must be retired by age 70
Params.Jrmin=60-Params.agejshifter; % =41, the first period in which you can be retired
Params.Jrmax=70-Params.agejshifter; % =51, the period by which you must be retired

% Pensions
Params.pension=0.3;

% Age-dependent labor productivity units (now up to age 70, as people may keep working until then)
Params.kappa_j=[linspace(0.5,2,30),linspace(2,1,Params.Jrmax-30),zeros(1,Params.J-Params.Jrmax)];
% Exogenous shock process: AR1 on labor productivity units
Params.rho_zprod=0.9;
Params.sigma_epsilon_zprod=0.03;

% Health: three-state markov, good (1), fair (2), poor (3). The probability of health getting worse rises with age.
Params.prob_goodtofair=0.02+0.002*(Params.agej-1); % probability of going from good to fair health, by age
Params.prob_fairtopoor=0.03+0.003*(Params.agej-1); % probability of going from fair to poor health, by age
Params.prob_fairtogood=0.15; % probability of recovering from fair to good health
Params.prob_poortofair=0.1; % probability of recovering from poor to fair health
% Health also affects labor productivity: earnings are w*kappa_j*zprod*healthprod
Params.healthprod_good=1;
Params.healthprod_fair=0.85;
Params.healthprod_poor=0.6;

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

% Retired grid: 0 is working, 1 is retired
retired_grid=[0;1];

% Stacked column vector for the three endogenous states
a_grid=[asset_grid; house_grid; retired_grid];

% AR(1) process for zprod (labor productivity units)
[zprod_grid,pi_zprod]=discretizeAR1_FarmerToda(0,Params.rho_zprod,Params.sigma_epsilon_zprod,n_zprod);
zprod_grid=exp(zprod_grid); % Take exponential of the grid
[mean_zprod,~,~,~]=MarkovChainMoments(zprod_grid,pi_zprod); % Mean of the grid so as can normalise it
zprod_grid=zprod_grid./mean_zprod; % Normalise the grid on zprod (so that the mean of zprod is 1)

% Health: the grid values are just labels, 1=good, 2=fair, 3=poor
health_grid=[1;2;3];

% The joint grid on (zprod,health) is the same for all ages, but the transition matrix depends on age (because of health)
z_grid_J=[zprod_grid; health_grid].*ones(1,N_j); % stacked column vector, one column per age
pi_z_J=zeros(prod(n_z),prod(n_z),N_j);
for jj=1:N_j
    pi_health=[1-Params.prob_goodtofair(jj)-0.2*Params.prob_goodtofair(jj), Params.prob_goodtofair(jj), 0.2*Params.prob_goodtofair(jj);...
        Params.prob_fairtogood, 1-Params.prob_fairtogood-Params.prob_fairtopoor(jj), Params.prob_fairtopoor(jj);...
        0, Params.prob_poortofair, 1-Params.prob_poortofair];
    pi_z_J(:,:,jj)=kron(pi_health,pi_zprod); % zprod is the first exogenous state, so it is the 'inner' one in the kron
end
% pi_z_J(:,:,jj) is the transition matrix from period jj to jj+1

d_grid=[]; % No decision variables

%% Now, create the return function
DiscountFactorParamNames={'beta','sj'};

ReturnFn=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health,w,r,prent,sigma,theta,upsilon,gamma,phi,delta_o,psi_good,psi_fair,psi_poor,healthprod_good,healthprod_fair,healthprod_poor,agej,Jrmin,Jrmax,pension,kappa_j,wg1,wg2,wg3,beta,sj) ...
    LifeCycleModel44A_ReturnFn(aprime,houseprime,retiredprime,a,house,retired,zprod,health,w,r,prent,sigma,theta,upsilon,gamma,phi,delta_o,psi_good,psi_fair,psi_poor,healthprod_good,healthprod_fair,healthprod_poor,agej,Jrmin,Jrmax,pension,kappa_j,wg1,wg2,wg3,beta,sj);
% (aprime,houseprime,retiredprime,a,house,retired,zprod,health,...): three next-period endogenous states,
% then three current endogenous states, then the two exogenous states, then parameters.

%% Solve the value function
% Divide-and-conquer and the grid interpolation layer are applied (only) to the first endogenous state, assets.
vfoptions.divideandconquer=1; % turn on divide-and-conquer
vfoptions.gridinterplayer=1; % turn on grid interpolation layer
vfoptions.ngridinterp=20; % 20 evenly-spaced points between each pair of consecutive grid points on the first endogenous state
simoptions.gridinterplayer=vfoptions.gridinterplayer; % grid interpolation layer must also be set in simoptions (it changes Policy size/interpretation)
simoptions.ngridinterp=vfoptions.ngridinterp;

disp('Solve for Value fn and Policy fn using ValueFnIter command')
vfoptions.verbose=1; % give feedback
tic;
[V,Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid_J,pi_z_J,ReturnFn,Params,DiscountFactorParamNames,[],vfoptions);
vftime=toc

% V is (a,house,retired,zprod,health,j)
size(V)
% Policy is (aprime,houseprime,retiredprime) as a function of (a,house,retired,zprod,health,j)
% (with the grid interpolation layer there is also a further Policy entry that is related to aprime on the interpolation layer)
size(Policy)

%% Initial distribution of agents at birth (j=1)
% All agents are born with zero assets and zero housing (so they are renters at j=1), working, median zprod, and good health.
jequaloneDist=zeros([n_a,n_z],'gpuArray');
[~,zeroassetindex]=min(abs(asset_grid));
jequaloneDist(zeroassetindex,1,1,floor((n_zprod+1)/2),1)=1;

%% Stationary distribution of households
Params.mewj=ones(1,Params.J); % Marginal distribution of households over age
for jj=2:length(Params.mewj)
    Params.mewj(jj)=Params.sj(jj-1)*Params.mewj(jj-1);
end
Params.mewj=Params.mewj./sum(Params.mewj); % Normalize to one
AgeWeightsParamNames={'mewj'};

StationaryDist=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z_J,Params,simoptions);

%% FnsToEvaluate are how we say what we want to graph the life-cycles of
% First inputs must be (aprime,houseprime,retiredprime,a,house,retired,zprod,health), then any relevant parameters.
FnsToEvaluate.retired=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health) retired; % =1 if retired
FnsToEvaluate.earnings=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health,w,kappa_j,healthprod_good,healthprod_fair,healthprod_poor) (1-retired)*w*kappa_j*zprod*(healthprod_good*(health==1)+healthprod_fair*(health==2)+healthprod_poor*(health==3)); % labor earnings
FnsToEvaluate.assets=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health) a; % financial assets
FnsToEvaluate.housing=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health) house; % current housing stock
FnsToEvaluate.homeownership=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health) (houseprime>0); % =1 if owner next period, =0 if renter
FnsToEvaluate.poorhealth=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health) (health==3); % =1 if in poor health
FnsToEvaluate.retiredpoorhealth=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health) retired*(health==3); % =1 if retired and in poor health
FnsToEvaluate.retiredgoodhealth=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health) retired*(health==1); % =1 if retired and in good health
FnsToEvaluate.goodhealth=@(aprime,houseprime,retiredprime,a,house,retired,zprod,health) (health==1); % =1 if in good health

%% Calculate the life-cycle profiles
AgeConditionalStats=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid_J,simoptions);

%% Plot the life-cycle profiles
agevec=Params.agejshifter+(1:1:Params.J);

figure(1)
subplot(3,2,1); plot(agevec,AgeConditionalStats.earnings.Mean)
title('Life Cycle Profile: Labor Earnings')
subplot(3,2,2); plot(agevec,AgeConditionalStats.retired.Mean)
title('Fraction retired (by age)')
ylim([0,1])
subplot(3,2,3); plot(agevec,AgeConditionalStats.assets.Mean)
title('Life Cycle Profile: Financial Assets (a)')
subplot(3,2,4); plot(agevec,AgeConditionalStats.housing.Mean)
title('Life Cycle Profile: Housing (house)')
subplot(3,2,5); plot(agevec,AgeConditionalStats.homeownership.Mean)
title('Home-ownership rate (by age)')
ylim([0,1])
subplot(3,2,6); plot(agevec,AgeConditionalStats.poorhealth.Mean)
title('Fraction in poor health (by age)')
ylim([0,1])

% Health drives the variation in retirement ages: compare the fraction retired among those in poor health and in good health
ages6070=(Params.Jrmin-1):Params.Jrmax; % model periods for ages 59 to 70
figure(2)
plot(agevec(ages6070),AgeConditionalStats.retiredpoorhealth.Mean(ages6070)./AgeConditionalStats.poorhealth.Mean(ages6070))
hold on
plot(agevec(ages6070),AgeConditionalStats.retiredgoodhealth.Mean(ages6070)./AgeConditionalStats.goodhealth.Mean(ages6070))
plot(agevec(ages6070),AgeConditionalStats.retired.Mean(ages6070))
hold off
legend('poor health','good health','everyone','location','northwest')
title('Fraction retired, by health')
xlabel('Age')
ylim([0,1])
