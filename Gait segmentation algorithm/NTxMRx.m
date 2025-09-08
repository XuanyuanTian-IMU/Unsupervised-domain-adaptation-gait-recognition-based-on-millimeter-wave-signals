function [retVal] = NTxMRx(fileName)
numLanes = 4; 
fid = fopen(fileName,'r'); 
adcData = fread(fid, 'int16');
fclose(fid);
adcData = reshape(adcData, numLanes*2, []);
rawdata = adcData([1,2,3,4],:) + sqrt(-1)*adcData([5,6,7,8],:);
retVal = rawdata;
