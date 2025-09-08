function [NTxRawdata]=NTxRawdata(ADC_sample,Num_chirp,frame,fileName,channel)
%%
a=NTxMRx(fileName).';
b=a(:,channel);
x1=size(b,1);
c=reshape(b,x1/frame,frame);
kk=zeros(ADC_sample,Num_chirp*frame); % 256*(255*180)
for i=1:frame % i的范围为1到180
    d=c(:,i);
    x2=size(d,1);
    kk(:,1+((i-1)*Num_chirp):i*Num_chirp)=reshape(d,x2/Num_chirp,Num_chirp);
end
NTxRawdata=kk;
clc