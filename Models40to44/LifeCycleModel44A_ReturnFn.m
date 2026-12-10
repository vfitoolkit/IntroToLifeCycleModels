function F=LifeCycleModel44A_ReturnFn(aprime,houseprime,retiredprime,a,house,retired,zprod,health,w,r,prent,sigma,theta,upsilon,gamma,phi,delta_o,psi_good,psi_fair,psi_poor,healthprod_good,healthprod_fair,healthprod_poor,agej,Jrmin,Jrmax,pension,kappa_j,wg1,wg2,wg3,beta,sj)
% The three next-period endogenous states (aprime,houseprime,retiredprime), the
% three current endogenous states (a,house,retired), the two exogenous states
% (zprod,health), then parameters.
% The housing part is exactly as in Life-Cycle Model 40.

F=-Inf;

% Income (working vs retired). Note that it is whether you are retired, not your age, that decides this
if retired==0
    healthprod=healthprod_good*(health==1)+healthprod_fair*(health==2)+healthprod_poor*(health==3); % poor health lowers labor productivity
    income=w*kappa_j*zprod*healthprod;
else
    income=pension;
end

% Housing transactions cost (paid when house changes; proportional to current house)
if houseprime==house
    tau_house=0;
else
    tau_house=phi*house;
end

% Resources available before purchasing new house and choosing aprime
resources=income+(1+r)*a+(1-delta_o)*house-tau_house;

if houseprime==0
    %% Renter: chooses housing services d at rental price prent (solved analytically, see Life-Cycle Model 40)
    cspend=resources-aprime; % cspend=c+prent*d
    if cspend>0
        if upsilon==0
            c=theta*cspend;
            d=(1-theta)*cspend/prent;
        else
            c=cspend/(1+(prent^(upsilon/(upsilon-1)))*((theta/(1-theta))^(1/(upsilon-1))));
            d=(cspend-c)/prent;
        end
        if c>0 && d>0
            if upsilon==0
                uinner=(c^theta)*(d^(1-theta));
            else
                uinner=(theta*(c^upsilon)+(1-theta)*(d^upsilon))^(1/upsilon);
            end
            F=(uinner^(1-sigma))/(1-sigma);
        end
    end
    % Renter cannot borrow
    if aprime<0
        F=-Inf;
    end
else
    %% Owner: housing services equal to the size of the house, houseprime
    c=resources-aprime-houseprime;
    if c>0
        if upsilon==0
            uinner=(c^theta)*(houseprime^(1-theta));
        else
            uinner=(theta*(c^upsilon)+(1-theta)*(houseprime^upsilon))^(1/upsilon);
        end
        F=(uinner^(1-sigma))/(1-sigma);
    end
    % Collateral constraint: mortgage cannot exceed (1-gamma) of the house value
    if aprime<-(1-gamma)*houseprime
        F=-Inf;
    end
end

% Disutility of working, which depends on health (health=1 good, =2 fair, =3 poor)
working=1-retired;
psi_health=psi_good*(health==1)+psi_fair*(health==2)+psi_poor*(health==3);
F=F-psi_health*working;

% Retirement rules
if retired==1 && retiredprime==0
    F=-Inf; % retirement is absorbing, cannot un-retire
end
if retiredprime==1 && retired==0 && agej+1<Jrmin
    F=-Inf; % cannot retire before age Jrmin
end
if retiredprime==0 && agej+1>=Jrmax
    F=-Inf; % must be retired by age Jrmax
end

% Warm glow of bequest (only near end of life), on terminal financial+housing wealth
if agej>=Jrmax+5
    bequest=aprime+(1-delta_o)*houseprime;
    if bequest>-wg2 % keep argument of (1+bequest/wg2) positive
        warmglow=wg1*((1+bequest/wg2)^(1-wg3))/(1-wg3);
        warmglow=beta*(1-sj)*warmglow; % only get warm glow next period if die
        F=F+warmglow;
    end
end

end
