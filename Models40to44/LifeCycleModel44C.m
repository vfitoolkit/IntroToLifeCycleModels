%% Life-Cycle Model 44C: One standard endogenous state and two experienceassetz (Human Capital and Earnings-Indexed Pensions)
% Three endogenous states: a (assets), hc (human capital), ebar (lifetime average earnings)
% One decision variable: h, fraction of time worked
% One exogenous state: z (AR(1) on labor productivity units)
%
% This adds human capital to Life-Cycle Model 43. In Life-Cycle Model 43 the
% pension depends on lifetime average earnings, ebar, which is an
% experienceassetz: ebarprime(h,ebar,z). Now earnings also depend on human
% capital, hc, which accumulates through 'learning-by-doing' when working,
% and the amount learned depends on z. So hc is also an experienceassetz:
% hcprime(h,hc,z).
%
% With two experience assets, both of them are the 'later' endogenous
% states, and n_a=[n_assets,n_hc,n_ebar]. We set
%    vfoptions.experienceassetz=2
% to say that there are two of them (rather than =1 for one).
%
% Both experience assets have to be given by the one aprimeFn. It takes
% (d,a2_1,a2_2,z,whicha,...) as its first inputs: the decision variable,
% the two experience assets, the exogenous state, and then 'whicha', which
% says which of the two experience assets to return the next period value
% of. So aprimeFn(h,hc,ebar,z,1,...) should be hcprime and
% aprimeFn(h,hc,ebar,z,2,...) should be ebarprime. (The toolkit calls it
% once for each of them; it has to be done like this because on the gpu a
% function can only have one output.)
%
% Because the next period values of the experienceassetz are not chosen
% directly, they are not inputs to ReturnFn nor FnsToEvaluate, which have
% (h,aprime,a,hc,ebar,z,...) as their first inputs.

%% How does VFI Toolkit think about this?
%
% One decision variable: h, fraction of time worked
% Three endogenous state variables: a, assets (total household savings); hc, human capital; ebar, lifetime average earnings
% One stochastic exogenous state variable: z, an AR(1) process (in logs), idiosyncratic shock to labor productivity units
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=11; % Endogenous labour choice (fraction of time worked)
n_a=[151,21,21]; % Endogenous asset holdings, human capital, lifetime average earnings
n_z=7; % Exogenous labor productivity units shock
% With two experience assets the expectation of next period value has to interpolate over both of them,
% which needs arrays of size about n_d*n_a(1)*n_a(2)*n_a(3)*n_z*n_z, so the grids here are kept small.
% (With 21 points on h, [201,15,21] on the endogenous states and 11 points on z this runs out of gpu memory.)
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

% Human capital: learning-by-doing
Params.hc_accum=[0.08*ones(1,20),0.02*ones(1,Params.J-20)]; % human capital gained per unit of z*h: learn faster when young (ages less than 40)
Params.delta_hc=0.02; % human capital depreciates 2% per period

% Pensions (as in Life-Cycle Model 43)
Params.pensionbp1=0.2; % first bend point
Params.pensionbp2=1.2; % second bend point
Params.pensionrate1=0.9; % marginal replacement rate below the first bend point
Params.pensionrate2=0.32; % marginal replacement rate between the bend points
Params.pensionrate3=0.15; % marginal replacement rate above the second bend point
Params.pensionscale=1; % scales the whole pension formula
Params.pensionmin=0.05; % a minimum pension, paid even to someone who never worked

% Exogenous shock process: AR1 on labor productivity units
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

% Warm glow of bequest
Params.wg1=0.3; % (relative) importance of bequests
Params.wg2=3; % degree to which bequests are a luxury good (>0; larger wg2 makes bequests more of a luxury)
Params.wg3=Params.sigma; % By using the same curvature as the utility of consumption it makes it much easier to guess appropriate parameter values for the warm glow

%% Grids
asset_grid=10*(linspace(0,1,n_a(1)).^3)'; % The ^3 means most points are near zero, which is where the derivative of the value fn changes most.

% Because hc and ebar are experienceassetz, they will be interpolated onto their grids and so we need less grid points than usual
hc_grid=linspace(0.25,2.5,n_a(2))';
ebar_grid=linspace(0,2.5,n_a(3))'; % ebar_grid starts at zero, someone who never works has zero lifetime average earnings

% First, the AR(1) process z
[z_grid,pi_z]=discretizeAR1_FarmerToda(0,Params.rho_z,Params.sigma_epsilon_z,n_z);
z_grid=exp(z_grid); % Take exponential of the grid
[mean_z,~,~,~]=MarkovChainMoments(z_grid,pi_z); % Calculate the mean of the grid so as can normalise it
z_grid=z_grid./mean_z; % Normalise the grid on z (so that the mean of z is exactly 1)

% Grid for labour choice
h_grid=linspace(0,1,n_d)'; % Notice that it is imposing the 0<=h<=1 condition implicitly
d_grid=h_grid;
% Put the three grids together
a_grid=[asset_grid; hc_grid; ebar_grid]; % 'stacked-column vector'

%% experienceassetz: aprimeFn
% Two experience assets, so two laws of motion, chosen between by whicha
vfoptions.experienceassetz=2; % Using two experience-asset-z
vfoptions.aprimeFn=@(h,hc,ebar,z,whicha,w,agej,Jr,hc_accum,delta_hc) ...
    (whicha==1)*((1-delta_hc)*hc+hc_accum*z*h) ...
    + (whicha==2)*((agej<Jr)*(ebar+(w*hc*z*h-ebar)/agej)+(agej>=Jr)*ebar);
% whicha=1: hcprime(h,hc,z), learning-by-doing, more is learned when working more and when z is high
% whicha=2: ebarprime(h,hc,ebar,z), the running average of earnings w*hc*z*h, frozen once retired (as in Life-Cycle Model 43)
% The first five inputs must be (d,a2_1,a2_2,z,whicha), then any parameters

% We also need to tell simoptions about the experienceassetz
simoptions.experienceassetz=2;
simoptions.aprimeFn=vfoptions.aprimeFn;
simoptions.d_grid=d_grid; % Needed to handle aprimeFn
simoptions.a_grid=a_grid; % Needed to handle aprimeFn
simoptions.z_grid=z_grid; % Needed to handle aprimeFn (because it depends on z)

% Use divide-and-conquer and grid interpolation layer on the standard endogenous state, assets (see Life-Cycle Models 29 and 30)
vfoptions.divideandconquer=1; % turn on divide-and-conquer
vfoptions.gridinterplayer=1; % turn on grid interpolation layer
vfoptions.ngridinterp=20; % 20 evenly-spaced points between each pair of consecutive a_grid points
% vfoptions.lowmemory=1; % default=0, set =1 to use loops (over z) if you get a gpu out-of-memory error, the loops reduce memory use but slow the runtimes
simoptions.gridinterplayer=vfoptions.gridinterplayer; % grid interpolation layer must also be set in simoptions (because it changes Policy size/interpretation)
simoptions.ngridinterp=vfoptions.ngridinterp;

%% Now, create the return function
DiscountFactorParamNames={'beta','sj'};

ReturnFn=@(h,aprime,a,hc,ebar,z,w,sigma,psi,eta,agej,Jr,r,pensionbp1,pensionbp2,pensionrate1,pensionrate2,pensionrate3,pensionscale,pensionmin,wg1,wg2,wg3,beta,sj)...
    LifeCycleModel44C_ReturnFn(h,aprime,a,hc,ebar,z,w,sigma,psi,eta,agej,Jr,r,pensionbp1,pensionbp2,pensionrate1,pensionrate2,pensionrate3,pensionscale,pensionmin,wg1,wg2,wg3,beta,sj);
% Notice how we have (h,aprime,a,hc,ebar,z,...)
% Because hc and ebar are experienceassetz, we do not include hcprime and
% ebarprime as they are not chosen directly.

%% Solve the value function iteration problem
disp('Solve for Value fn and Policy fn using ValueFnIter command')
vfoptions.verbose=1; % give feedback
tic;
[V, Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j, d_grid, a_grid, z_grid, pi_z, ReturnFn, Params, DiscountFactorParamNames, [], vfoptions);
toc

% V is (a,hc,ebar,z,j)
size(V)
% Policy is
size(Policy)
% Policy(1,...) is h, Policy(2,...) is aprime. There is no hcprime nor
% ebarprime in Policy, because they are not chosen directly. (With the grid
% interpolation layer there is also a further Policy entry that is related
% to aprime on the interpolation layer.)

%% Initial distribution of agents at birth (j=1)
jequaloneDist=zeros([n_a,n_z],'gpuArray'); % Put no households anywhere on grid
[~,hconeindex]=min(abs(hc_grid-1));
jequaloneDist(1,hconeindex,1,floor((n_z+1)/2))=1; % All agents start with zero assets, human capital of one, zero lifetime average earnings, and the median shock

%% We now compute the 'stationary distribution' of households
Params.mewj=ones(1,Params.J); % Marginal distribution of households over age
for jj=2:length(Params.mewj)
    Params.mewj(jj)=Params.sj(jj-1)*Params.mewj(jj-1);
end
Params.mewj=Params.mewj./sum(Params.mewj); % Normalize to one
AgeWeightsParamNames={'mewj'}; % So VFI Toolkit knows which parameter is the mass of agents of each age
StationaryDist=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);

%% FnsToEvaluate are how we say what we want to graph the life-cycles of
% Like with return function, we have to include (h,aprime,a,hc,ebar,z) as first inputs, then just any relevant parameters.
FnsToEvaluate.fractiontimeworked=@(h,aprime,a,hc,ebar,z) h; % h is fraction of time worked
FnsToEvaluate.earnings=@(h,aprime,a,hc,ebar,z,w,agej,Jr) (agej<Jr)*w*hc*z*h; % labor earnings (zero in retirement)
FnsToEvaluate.humancapital=@(h,aprime,a,hc,ebar,z) hc; % hc is human capital
FnsToEvaluate.entitlement=@(h,aprime,a,hc,ebar,z) ebar; % ebar is lifetime average earnings so far
FnsToEvaluate.assets=@(h,aprime,a,hc,ebar,z) a; % a is the current asset holdings
FnsToEvaluate.pension=@(h,aprime,a,hc,ebar,z,agej,Jr,pensionbp1,pensionbp2,pensionrate1,pensionrate2,pensionrate3,pensionscale,pensionmin) (agej>=Jr)*max(pensionscale*(pensionrate1*min(ebar,pensionbp1)+pensionrate2*max(min(ebar,pensionbp2)-pensionbp1,0)+pensionrate3*max(ebar-pensionbp2,0)),pensionmin); % the pension actually received (zero while working)

%% Calculate the life-cycle profiles
AgeConditionalStats=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

%% Plot the life cycle profiles
agevec=Params.agejshifter+(1:1:Params.J);
figure(1)
subplot(3,2,1); plot(agevec,AgeConditionalStats.fractiontimeworked.Mean)
title('Life Cycle Profile: Fraction Time Worked (h)')
subplot(3,2,2); plot(agevec,AgeConditionalStats.earnings.Mean)
title('Life Cycle Profile: Labor Earnings (w hc z h)')
subplot(3,2,3); plot(agevec,AgeConditionalStats.humancapital.Mean)
title('Life Cycle Profile: Human Capital (hc)')
subplot(3,2,4); plot(agevec,AgeConditionalStats.entitlement.Mean)
title('Life Cycle Profile: Lifetime Average Earnings (ebar)')
subplot(3,2,5); plot(agevec,AgeConditionalStats.pension.Mean)
title('Life Cycle Profile: Pension')
subplot(3,2,6); plot(agevec,AgeConditionalStats.assets.Mean)
title('Life Cycle Profile: Assets (a)')

fprintf('At the first year of retirement: pension mean %1.4f, Gini %1.4f \n',AgeConditionalStats.pension.Mean(Params.Jr),AgeConditionalStats.pension.Gini(Params.Jr))
fprintf('At the first year of retirement: lifetime average earnings mean %1.4f, Gini %1.4f \n',AgeConditionalStats.entitlement.Mean(Params.Jr),AgeConditionalStats.entitlement.Gini(Params.Jr))
