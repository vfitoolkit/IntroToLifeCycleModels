function [e_grid,pi_e]=LifeCycleModelA12_EiidShockFn(sigma_epsilon_e,n_e)
% Note: contents are essentially just copy-paste of how we created e_grid and pi_e in Life-Cycle Model 11.

[e_grid,pi_e]=discretizeIIDNormal_TanakaToda(0,sigma_epsilon_e,n_e); % pi_e is a column vector of probabilities, which is what VFI Toolkit uses for i.i.d. variables
e_grid=exp(e_grid); % Take exponential of the grid
mean_e=pi_e'*e_grid; % Mean of e (pi_e is the distribution of e)
e_grid=e_grid./mean_e; % Normalise the grid on z (so that the mean of e is 1)

end