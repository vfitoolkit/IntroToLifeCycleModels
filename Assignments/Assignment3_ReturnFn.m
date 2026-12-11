function F=Assignment3_ReturnFn(aprime,a,z,w,sigma,agej,Jr,pension,r,kappa_j,aprimemin)
% Same as LifeCycleModel10_ReturnFn, except
%  (i) next period assets must be at least aprimemin (the borrowing limit, which depends on age), and
%  (ii) there is no warm-glow of bequests (with borrowing, households could die in debt, and the
%       warm-glow function is not defined for negative bequests).

F=-Inf;

if agej<Jr % If working age
    c=w*kappa_j*z+(1+r)*a-aprime; % z is stochastic endowment
else % Retirement
    c=pension+(1+r)*a-aprime;
end

if c>0 && aprime>=aprimemin % aprime>=aprimemin is the borrowing limit
    F=(c^(1-sigma))/(1-sigma); % The utility function
end

end
