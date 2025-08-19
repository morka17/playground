import { v2 as cloudinary } from 'cloudinary';
import envConfig from '../config/env.config';

// Configure Cloudinary
cloudinary.config({
  cloud_name: envConfig.cloudinaryCloudName,
  api_key: envConfig.cloudinaryApiKey,
  api_secret: envConfig.cloudinaryApiSecret,
});

export default cloudinary; 