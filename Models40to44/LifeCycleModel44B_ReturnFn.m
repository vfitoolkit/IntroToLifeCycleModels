function F=LifeCycleModel44B_ReturnFn(p,aprime,houseprime,a,house,hc,z,w,r,prent,psi,sigma,theta,upsilon,gamma,phi,delta_o,agej,Jr,pension,wg1,wg2,wg3,beta,sj)
% The decision variable (p), the two next-period standard endogenous states
% (aprime,houseprime), the three current endogenous states (a,house,hc), the
% exogenous state (z), then parameters. hc is an experienceasset, so hcprime
% is not chosen and is not an input.
% The housing part is exactly as in Life-Cycle Model 40.

F=-Inf;

% Income (working age vs retired)
if agej<Jr
    income=w*hc*z*p; % earnings depend on human capital, and are zero if not working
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
            F=(uinner^(1-sigma))/(1-sigma)-psi*p;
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
        F=(uinner^(1-sigma))/(1-sigma)-psi*p;
    end
    % Collateral constraint: mortgage cannot exceed (1-gamma) of the house value
    if aprime<-(1-gamma)*houseprime
        F=-Inf;
    end
end

% Cannot work in retirement
if agej>=Jr && p==1
    F=-Inf;
end

% Warm glow of bequest (only near end of life), on terminal financial+housing wealth
if agej>=Jr+10
    bequest=aprime+(1-delta_o)*houseprime;
    if bequest>-wg2 % keep argument of (1+bequest/wg2) positive
        warmglow=wg1*((1+bequest/wg2)^(1-wg3))/(1-wg3);
        warmglow=beta*(1-sj)*warmglow; % only get warm glow next period if die
        F=F+warmglow;
    end
end

end
