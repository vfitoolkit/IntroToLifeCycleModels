%% Life-Cycle Model 25: Two-Layer Permanent Types
% Life-Cycle Model 23 gave agents a permanent type for the fixed-effect in
% earnings, alpha_i. Life-Cycle Model 24 gave agents a permanent type for
% the discount factor, beta, and used names for the types. Here we do both
% at once: agents have a permanent type in each of two 'layers'.

% VFI Toolkit does this with the PType2L commands. The top layer is named
% (Names_i, a cell array), and the bottom layer is numeric (N_i). So here
% the top layer is patience, {'patient','impatient'}, and the bottom layer
% is the five values of the earnings fixed-effect alpha_i. There are
% therefore 2*5=10 permanent types in total.

% Anything that depends on the top layer is a structure keyed by Names_i.
% So Params.beta.patient and Params.beta.impatient, exactly as in
% Life-Cycle Model 24. And anything that depends on the bottom layer is a
% vector of length N_i, exactly as in Life-Cycle Model 23. Something that
% depends on both is a structure keyed by Names_i whose entries are vectors
% of length N_i, which is what we do with alpha_i.

% Why bother with two layers rather than just making one list of ten types?
% Because the distribution of the bottom layer is allowed to depend on the
% top layer. That means the two layers can be correlated, which is the
% thing you cannot do with a single layer. Empirically, patience and
% earnings ability are positively correlated, and the two compound each
% other: the patient save more out of any given income, and they are also
% the ones with the higher incomes. We will solve the model once and then
% compute the agent distribution twice, once with the two layers correlated
% and once with them independent, to see what this correlation does to the
% level and to the dispersion of wealth.

%% How does VFI Toolkit think about this?
%
% One decision variable: h, fraction of time worked
% One endogenous state variable: a, assets (total household savings)
% Two stochastic exogenous state variables: z, a persistent markov shock, and e, a transitory i.i.d. shock
% Two layers of permanent type: patience (top, named) and the earnings fixed-effect (bottom, numeric)
% Age: j

%% Begin setting up to use VFI Toolkit to solve
% Lets model agents from age 20 to age 100, so 81 periods

Params.agejshifter=19; % Age 20 minus one. Makes keeping track of actual age easy in terms of model age
Params.J=100-Params.agejshifter; % =81, Number of period in life-cycle

% Grid sizes to use
n_d=51; % Endogenous labour choice (fraction of time worked)
n_a=201; % Endogenous asset holdings
n_z=21; % Exogenous labor productivity units shocks, persistent
n_e=3; % Exogenous labor productivity units shocks, transitory
N_j=Params.J; % Number of periods in finite horizon

% The two layers of permanent type
Names_i={'patient','impatient'}; % Top layer: named, as in Life-Cycle Model 24
N_i=5; % Bottom layer: numeric, as in Life-Cycle Model 23
% Note: N_i is allowed to be a structure keyed by Names_i, so the number of
% bottom-layer types can differ across top-layer types. We do not use that
% here, as we want the same five ability types for both patience types.

%% Parameters

% Discount rate: depends on the top layer, so it is a structure keyed by Names_i
Params.beta.patient = 0.96;
Params.beta.impatient = 0.90;

% Fixed-effect in earnings: depends on the bottom layer, so it is a vector of length N_i
% (it is written as a structure keyed by Names_i, whose entries are the vectors, because
%  a parameter that depends on the top layer must always be given that way)
Params.alpha_i.patient  =exp([0.5,0.3,0,-0.3,-0.5]); % Roughly: increase earnings by 50%, 30%, 0, -30%, -50%
Params.alpha_i.impatient=exp([0.5,0.3,0,-0.3,-0.5]); % The same five ability types for both

% Distribution of the top layer (how many agents are patient)
TopPTypeDistParamNames={'betadist'};
Params.betadist=[0.6,0.4]; % Must sum to one. Implicitly in the same order as Names_i

% Distribution of the bottom layer, conditional on the top layer.
% This is the whole point of using two layers: ability and patience are correlated.
PTypeDistParamNames={'alphadist'};
Params.alphadist.patient  =[0.25,0.25,0.30,0.15,0.05]; % patient agents skew towards high ability
Params.alphadist.impatient=[0.05,0.15,0.30,0.25,0.25]; % impatient agents skew towards low ability
% Each must sum to one. Note that they are in the same order as alpha_i,
% which runs from the highest fixed-effect to the lowest.

% Later on we will redo the agent distribution with the two layers independent.
% To change only the correlation, and not the marginal distribution of
% ability, we give both types the ability distribution of the population as a whole.
Params.alphadist_independent=Params.betadist(1)*Params.alphadist.patient+Params.betadist(2)*Params.alphadist.impatient;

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

% Life-cycle profile of earnings
Params.kappa_j=[linspace(0.5,2,Params.Jr-15),linspace(2,1,14),zeros(1,Params.J-Params.Jr+1)];

% Exogenous shock processes
Params.rho_z=0.9;
Params.sigma_epsilon_z=0.02;
Params.sigma_epsilon_e=0.2;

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

% First, the AR(1) process z
[z_grid,pi_z]=discretizeAR1_FarmerToda(0,Params.rho_z,Params.sigma_epsilon_z,n_z);
z_grid=exp(z_grid); % Take exponential of the grid
[mean_z,~,~,~]=MarkovChainMoments(z_grid,pi_z); % Calculate the mean of the grid so as can normalise it
z_grid=z_grid./mean_z; % Normalise the grid on z (so that the mean of z is exactly 1)

% Second, the i.i.d. process e
[e_grid,pi_e]=discretizeIIDNormal_TanakaToda(0,Params.sigma_epsilon_e,n_e); % pi_e is a column vector of probabilities, which is what VFI Toolkit uses for i.i.d. variables
e_grid=exp(e_grid); % Take exponential of the grid
mean_e=pi_e'*e_grid;
e_grid=e_grid./mean_e; % Normalise the grid on e (so that the mean of e is exactly 1)

% We need to tell vfoptions and simoptions about e
vfoptions.n_e=n_e;
vfoptions.e_grid=e_grid;
vfoptions.pi_e=pi_e;
simoptions.n_e=vfoptions.n_e;
simoptions.e_grid=vfoptions.e_grid;
simoptions.pi_e=vfoptions.pi_e;

% Use divide-and-conquer and grid interpolation layer (see Life-Cycle Models 29 and 30)
vfoptions.divideandconquer=1;
vfoptions.gridinterplayer=1;
vfoptions.ngridinterp=20;
simoptions.gridinterplayer=vfoptions.gridinterplayer;
simoptions.ngridinterp=vfoptions.ngridinterp;

% Grid for labour choice
h_grid=linspace(0,1,n_d)'; % Notice that it is imposing the 0<=h<=1 condition implicitly
d_grid=h_grid;

%% Now, create the return function
DiscountFactorParamNames={'beta','sj'};

% We can reuse 'LifeCycleModel23_ReturnFn', as it already takes both alpha_i and beta
ReturnFn=@(h,aprime,a,z,e,w,sigma,psi,eta,agej,Jr,pension,r,alpha_i,kappa_j,wg1,wg2,wg3,beta,sj) ...
    LifeCycleModel23_ReturnFn(h,aprime,a,z,e,w,sigma,psi,eta,agej,Jr,pension,r,alpha_i,kappa_j,wg1,wg2,wg3,beta,sj);
% The return function does not need to know anything about permanent types.
% It just receives whatever alpha_i and beta are for the type currently being solved.

%% Solve the value function iteration problem
% Notice this is the PType2L command, and that it takes both Names_i (top layer) and N_i (bottom layer)
disp('Solve for Value fn and Policy fn using ValueFnIter_FHorz_PType2L command')
vfoptions.verbose=1; % give feedback at the top-level loop
tic;
[V, Policy]=ValueFnIter_FHorz_PType2L(n_d,n_a,n_z,N_j,Names_i,N_i,d_grid,a_grid,z_grid,pi_z,ReturnFn,Params,DiscountFactorParamNames,vfoptions);
toc

% V is a structure, nested by the two layers
% V.patient.ptype001 is the value function of the patient agents with the first value of alpha_i
% and so there are 2*5=10 of them in total

%% Now, we want to graph Life-Cycle Profiles

%% Initial distribution of agents at birth (j=1)
jequaloneDist=zeros([n_a,n_z,n_e],'gpuArray'); % Put no households anywhere on grid
jequaloneDist(1,floor((n_z+1)/2),floor((n_e+1)/2))=1; % All agents start with zero assets, and the median value of each shock

%% We now compute the 'stationary distribution' of households
Params.mewj=ones(1,Params.J); % Marginal distribution of households over age
for jj=2:length(Params.mewj)
    Params.mewj(jj)=Params.sj(jj-1)*Params.mewj(jj-1);
end
Params.mewj=Params.mewj./sum(Params.mewj); % Normalize to one
AgeWeightsParamNames={'mewj'}; % So VFI Toolkit knows which parameter is the mass of agents of each age

% Notice that the PType2L version takes the weights for both layers: TopPTypeDistParamNames and PTypeDistParamNames
StationaryDist=StationaryDist_FHorz_PType2L(jequaloneDist,AgeWeightsParamNames,TopPTypeDistParamNames,PTypeDistParamNames,Policy,n_d,n_a,n_z,N_j,Names_i,N_i,pi_z,Params,simoptions);

%% FnsToEvaluate are how we say what we want to graph the life-cycles of
FnsToEvaluate.fractiontimeworked=@(h,aprime,a,z,e) h; % h is fraction of time worked
FnsToEvaluate.earnings=@(h,aprime,a,z,e,w,kappa_j,alpha_i) w*h*kappa_j*alpha_i*z*e; % labor earnings
FnsToEvaluate.assets=@(h,aprime,a,z,e) a; % a is the current asset holdings
FnsToEvaluate.alpha_i=@(h,aprime,a,z,e,alpha_i) alpha_i; % the bottom-layer parameter
FnsToEvaluate.beta=@(h,aprime,a,z,e,beta) beta; % the top-layer parameter

%% Calculate the life-cycle profiles
AgeConditionalStats=LifeCycleProfiles_FHorz_PType2L(StationaryDist,Policy,FnsToEvaluate,Params,n_d,n_a,n_z,N_j,Names_i,N_i,d_grid,a_grid,z_grid,simoptions);

% We get statistics grouped over everyone, as in
% AgeConditionalStats.earnings.Mean
% for each of the top-layer types, as in
% AgeConditionalStats.earnings.patient.Mean
% and for each bottom-layer type within each top-layer type, as in
% AgeConditionalStats.earnings.patient.ptype001.Mean
% (conditioning on the bottom layer also conditions on the layer above).

%% Plot the life cycle profiles, grouped and by the top layer
figure(1)
subplot(2,1,1); plot(Params.agejshifter+(1:1:Params.J),AgeConditionalStats.earnings.Mean,Params.agejshifter+(1:1:Params.J),AgeConditionalStats.earnings.patient.Mean,Params.agejshifter+(1:1:Params.J),AgeConditionalStats.earnings.impatient.Mean)
title('Life Cycle Profile: Labor Earnings')
legend('Everyone','Patient','Impatient','location','northwest')
subplot(2,1,2); plot(Params.agejshifter+(1:1:Params.J),AgeConditionalStats.assets.Mean,Params.agejshifter+(1:1:Params.J),AgeConditionalStats.assets.patient.Mean,Params.agejshifter+(1:1:Params.J),AgeConditionalStats.assets.impatient.Mean)
title('Life Cycle Profile: Assets')
legend('Everyone','Patient','Impatient','location','northwest')
% The patient agents both earn more (because of the correlation we built
% into alphadist) and save more out of what they earn. The gap in assets is
% much larger than the gap in earnings, which is the two layers compounding.

%% What does the correlation between the two layers do to wealth?
AllStats=EvalFnOnAgentDist_AllStats_FHorz_PType2L(StationaryDist,Policy,FnsToEvaluate,Params,n_d,n_a,n_z,N_j,Names_i,N_i,d_grid,a_grid,z_grid,simoptions);

% Now redo the agent distribution with the two layers independent. Note
% that the value functions and policies do not change at all: they depend
% on the parameters, not on how many agents are of each type. So we only
% need to redo the agent distribution, not the value function iteration.
Params.alphadist.patient=Params.alphadist_independent;
Params.alphadist.impatient=Params.alphadist_independent;
StationaryDist_indep=StationaryDist_FHorz_PType2L(jequaloneDist,AgeWeightsParamNames,TopPTypeDistParamNames,PTypeDistParamNames,Policy,n_d,n_a,n_z,N_j,Names_i,N_i,pi_z,Params,simoptions);
AllStats_indep=EvalFnOnAgentDist_AllStats_FHorz_PType2L(StationaryDist_indep,Policy,FnsToEvaluate,Params,n_d,n_a,n_z,N_j,Names_i,N_i,d_grid,a_grid,z_grid,simoptions);

% Every statistic is available grouped over everyone (e.g. AllStats.assets.Gini),
% for each top-layer type (e.g. AllStats.assets.patient.Gini), and for each
% bottom-layer type within a top-layer type (e.g. AllStats.assets.patient.ptype001.Gini).
fprintf('\n Ability and patience correlated:  mean assets %1.4f, std dev %1.4f, coeff of variation %1.4f \n',AllStats.assets.Mean,AllStats.assets.StdDeviation,AllStats.assets.StdDeviation/AllStats.assets.Mean)
fprintf(' Ability and patience independent: mean assets %1.4f, std dev %1.4f, coeff of variation %1.4f \n',AllStats_indep.assets.Mean,AllStats_indep.assets.StdDeviation,AllStats_indep.assets.StdDeviation/AllStats_indep.assets.Mean)
fprintf(' Both have the same marginal distribution of ability and of patience, so the difference is the correlation alone \n')
fprintf(' Gini of assets: correlated %1.4f, independent %1.4f \n',AllStats.assets.Gini,AllStats_indep.assets.Gini)
fprintf(' Gini of assets within each top-layer type (correlated): patient %1.4f, impatient %1.4f \n',AllStats.assets.patient.Gini,AllStats.assets.impatient.Gini)
fprintf(' Mean assets of the patient with the highest ability (correlated): %1.4f \n',AllStats.assets.patient.ptype001.Mean)
% ptype001 is the first bottom-layer type, the first value of alpha_i (the highest), and conditioning on it also conditions on the top-layer type (patient)
% Note: the marginal distribution of each layer is identical across the
% two, by construction of alphadist_independent, so the only thing that
% changed is whether the high-ability agents are also the patient ones.
