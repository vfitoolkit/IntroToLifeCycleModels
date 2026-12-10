function housingservices=LifeCycleModel40_HousingServicesFn(aprime,houseprime,a,house,z,w,r,p,theta,upsilon,phi,delta_o,agej,Jr,pension,kappa_j)
% Returns housing services consumed this period:
%   d for renters (chosen at price p; here solved analytically), houseprime for owners.

% Income (working age vs retired)
if agej<Jr
    income=w*kappa_j*z;
else
    income=pension;
end

% Housing transactions cost (paid when house changes)
if houseprime==house
    tau_house=0;
else
    tau_house=phi*house;
end

resources=income+(1+r)*a+(1-delta_o)*house-tau_house;

if houseprime==0
    %% Renter (analytic split of cspend into c and p*d; see
    % http://discourse.vfitoolkit.com/t/models-with-housing-a-simplification-to-handle-renters-splitting-cspend-analytically-into-consumption-c-and-housing-services-d/653)
    cspend=resources-aprime; % cspend=c+p*d
    if upsilon==0
        c=theta*cspend;
        d=(1-theta)*cspend/p;
    else
        c=cspend/(1+(p^(upsilon/(upsilon-1)))*((theta/(1-theta))^(1/(upsilon-1))));
        d=(cspend-c)/p;
    end
    housingservices=d;
else
    %% Owner
    housingservices=houseprime;
end

end
