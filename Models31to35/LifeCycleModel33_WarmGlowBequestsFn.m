function W=LifeCycleModel33_WarmGlowBequestsFn(aprime,wg1,wg2,sigma,agej,J)

W=0;

if agej==J
    % Warm glow of bequests: bequests are a luxury good
    W=wg1*((1+aprime/wg2)^(1-sigma))/(1-sigma);
end

end
