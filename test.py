import UHI

site = UHI.SiteInfo()
climate = UHI.ClimateInfo()

print('场地边界条件:')
print(site)
print('气象条件:')
print(climate)
print("正午12点结果")
tempChanges = UHI.calculate(12, [climate], [site])
print('total',tempChanges['total'])
print('shortWave',tempChanges['shortWave'])
print('longWave',tempChanges['longWave'])
print('vapor',tempChanges['vapor'])
print('activities', tempChanges['activities'])